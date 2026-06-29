//===- GemvLowering.cpp - lower rock.gridwise_gemv -----------------------===//
//
// Copyright 2026 The MLIR Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// ============================================================
//
// lowers rock.gridwise_gemv (the zero-pad M=1 decode GEMV) into a
// block/threadwise kernel. Simplest-correct v1: one workgroup per nPerBlock
// output columns, each thread strides the K dimension accumulating a partial
// dot product, a gpu.subgroup_reduce(ADD) collapses the per-wave partials (the
// DPP lowering runs downstream in the pipeline), and an LDS round combines
// across waves; lane 0 of wave 0 writes each C column. No M tiling, no M pad.
//
// IR shape (per output column n owned by this block):
//   Before:
//     rock.gridwise_gemv %c = %a * %b  (a: <Gx1xK>, b: <GxKxN>, c: <Gx1xN>)
//   After (sketch):
//     %bid = rock.workgroup_id ; %tid = rock.workitem_id
//     scf.for n in [n_base, n_base+nPerBlock):
//       %acc = 0.0 : f32
//       transforming_for k in [tid, K) step blockSize:
//         %av = load A[g,0,k] ; %bv = load B[g,k,n]
//         %acc += (f32)%av * (f32)%bv
//       %wave = gpu.subgroup_reduce add %acc
//       [LDS combine across waves if blockSize > waveSize]
//       if leader: store C[g,0,n] = (destTy)%total
//
//===-----------------------------------------------------===//
#include "mlir/Dialect/Rock/IR/AmdArchDb.h"
#include "mlir/Dialect/Rock/IR/GetRockInfo.h"
#include "mlir/Dialect/Rock/IR/Rock.h"
#include "mlir/Dialect/Rock/IR/RockTypes.h"
#include "mlir/Dialect/Rock/IR/TransformMapBuilder.h"
#include "mlir/Dialect/Rock/Passes.h"
#include "mlir/Dialect/Rock/Tuning/GeneralGemmBlockStructure.h"
#include "mlir/Dialect/Rock/utility/builderUtils.h"
#include "mlir/Dialect/Rock/utility/loweringUtils.h"
#include "mlir/Dialect/Rock/utility/math.h"
#include "mlir/Dialect/Rock/utility/transformMapUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir {
namespace rock {
#define GEN_PASS_DEF_ROCKGEMVLOWERINGPASS
#include "mlir/Dialect/Rock/Passes.h.inc"
} // namespace rock
} // namespace mlir

#define DEBUG_TYPE "rock-gemv-lowering"

using namespace mlir;
using namespace mlir::rock;
using namespace mlir::arith;

namespace {
struct RockGemvLoweringPass
    : public rock::impl::RockGemvLoweringPassBase<RockGemvLoweringPass> {
  void runOnOperation() override;
};

struct GridwiseGemvRewritePattern : public OpRewritePattern<GridwiseGemvOp> {
  using OpRewritePattern<GridwiseGemvOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(GridwiseGemvOp op,
                                PatternRewriter &b) const override {
    Location loc = op.getLoc();

    Type elemTypeA = op.getA().getType().getElementType();
    Type elemTypeB = op.getB().getType().getElementType();
    Type destType = op.getC().getType().getElementType();
    // Accumulate in f32 (matches the microbench + WMMA accumulator).
    Type accType = b.getF32Type();

    ArrayRef<int64_t> aShape = op.getA().getType().getShape();
    ArrayRef<int64_t> bShape = op.getB().getType().getShape();
    int64_t G = aShape[0];
    int64_t K = aShape[1];
    int64_t N = bShape[2];

    GeneralGemmParamsAttr tuningParams = op.getParams();
    uint32_t blockSize = tuningParams.getBlockSize();
    int64_t nPerBlock = tuningParams.getNPerBlock();

    // Untransform A/B/C to (raw buffer, transform attrs) so loads/stores go
    // through the op's coordinate views (padding, layout) via TransformingForOp.
    // A/B go through their coordinate views for the K-reduction loads. C is
    // written via rock.threadwise_write_all on op.getC() so that
    // RockLinalgAlignPass fuses the output memref.copy AND any trailing
    // elementwise consumer (e.g. a broadcast bias add) into this writeback —
    // exactly as it does for a regular gemm. Do NOT fold the output copy here.
    Value aRaw, bRaw;
    ArrayAttr aTrs, bTrs;
    std::tie(aRaw, aTrs, std::ignore) = untransform(b, op.getA());
    std::tie(bRaw, bTrs, std::ignore) = untransform(b, op.getB());

    Value zeroIdx = ConstantIndexOp::create(b, loc, 0);
    Value zeroAcc = createZeroConstantOp(b, loc, accType);

    auto bid = WorkgroupIdOp::create(b, loc, b.getIndexType());
    auto tid = WorkitemIdOp::create(b, loc, b.getIndexType());

    // This block owns columns [n_base, n_base + nPerBlock). bid encodes
    // (g, nBlock) in row-major: g = bid / nBlocks, nBlock = bid % nBlocks.
    int64_t nBlocks = math_util::integer_divide_ceil(N, nPerBlock);
    Value nBlocksC = ConstantIndexOp::create(b, loc, nBlocks);
    Value gIdx = DivUIOp::create(b, loc, bid, nBlocksC);
    Value nBlockIdx = RemUIOp::create(b, loc, bid, nBlocksC);
    Value nPerBlockC = ConstantIndexOp::create(b, loc, nPerBlock);
    Value nBase = MulIOp::create(b, loc, nBlockIdx, nPerBlockC);

    // v3 (vectorized-along-N, concurrent, FULLY GENERAL over any
    // blockSize/nPerBlock). LAYOUT FACT: B is gemm-canonical <G,K,N> with N the
    // MINOR/contiguous axis (stride 1), so a thread that loads B[g,k, n..n+V)
    // gets ONE coalesced V*16-bit transaction. We therefore vectorize ALONG N:
    // the block's nPerBlock columns are partitioned into (nPerBlock/V) CONTIGUOUS
    // V-column vector-groups, and the scalar A[g,k,0] is splatted across the V
    // columns. The accumulator is a register-resident vector<V x f32> carried as
    // the scf.for iter_arg (no per-iter GpuAlloc round-trip — fixes the old
    // load/add/store-through-memory accumulator, limiter #4).
    //
    // Thread distribution mirrors the old (column,kSlice) scheme but the inner
    // unit is now a V-wide group:
    //   threadsPerGroup = max(1, blockSize / nGroups)   (K-splitters per group)
    //   grpStride       = blockSize / threadsPerGroup   (groups in flight / K-sl)
    //   myGrp0 = tid % grpStride ;  kSlice = tid / grpStride
    //   compute groups {myGrp0, myGrp0+grpStride, ...} < nGroups, K-stripe kSlice
    // Each group g covers contiguous columns [g*V, g*V+V); the per-group V-wide
    // partial is stored to the V contiguous LDS partial slots in one vector
    // store. The cross-wave reduce + drain below are PER-COLUMN on the f32 LDS
    // and are UNCHANGED — they just see V slots filled at once.
    //
    // Vector width V: divisibility-driven, general. V must divide nPerBlock (so
    // every V-group within the block is full) AND divide N (so the contiguous
    // vector InBoundsLoad of B[g,k,n:n+V] never reads past the real N columns —
    // the gemv pads N up to nPerBlock for tiling, but the underlying B buffer has
    // only N elements, and a vector load bypasses the per-element padding-view
    // bounds mask the old scalar path relied on). For tiny attention dots with
    // N=1 (the per-head score/context gemvs, shape <12x1x1> = <12x1x128>*<12x128x1>)
    // this gives V=1 (scalar, safe); N=12 -> V=4; N=1536 -> V=8. Choosing V from
    // nPerBlock ALONE caused an out-of-bounds vector load -> GPU "unspecified
    // launch failure" on the N=1 attention dots (found via full-model compile).
    auto dividesBoth = [&](int64_t v) {
      return (nPerBlock % v == 0) && (N % v == 0);
    };
    int64_t V = dividesBoth(8)   ? 8
                : dividesBoth(4) ? 4
                : dividesBoth(2) ? 2
                                 : 1;
    int64_t nGroups = nPerBlock / V;
    auto vecAccType = VectorType::get({V}, accType);
    auto vecBType = VectorType::get({V}, elemTypeB);

    int64_t threadsPerGroup = blockSize / nGroups;
    if (threadsPerGroup < 1)
      threadsPerGroup = 1;
    int64_t grpStride = blockSize / threadsPerGroup;
    Value nPerBlockIdx = nPerBlockC;
    Value grpStrideC = ConstantIndexOp::create(b, loc, grpStride);
    Value blockSizeC = ConstantIndexOp::create(b, loc, (int64_t)blockSize);
    Value vC = ConstantIndexOp::create(b, loc, V);
    Value myGrp0 = RemUIOp::create(b, loc, tid, grpStrideC);
    Value kSlice = DivUIOp::create(b, loc, tid, grpStrideC);
    // Threads with kSlice >= threadsPerGroup (only when grpStride*tpg <
    // blockSize, i.e. non-divisor configs) have no valid partials row.
    Value isActive = CmpIOp::create(
        b, loc, CmpIPredicate::ult, tid,
        ConstantIndexOp::create(b, loc, grpStride * threadsPerGroup));

    // ONE LDS buffer: results at [0, nPerBlock) (drain reads here unchanged);
    // K partials at [nPerBlock, nPerBlock + threadsPerGroup*nPerBlock), laid
    // out [kSlice][column] (full nPerBlock width per row so a thread processing
    // multiple groups writes distinct slots). One allocation so RockReuseLDSPass
    // can't alias the two concurrently-live regions; rock::gpuAlloc gives i8+view.
    int64_t partialsBase = nPerBlock;
    int64_t ldsTotal = nPerBlock + threadsPerGroup * nPerBlock;
    Value ldsResult = rock::gpuAlloc(b, loc, ldsTotal, accType,
                                     gpu::AddressSpace::Workgroup);
    Value partialsBaseC = ConstantIndexOp::create(b, loc, partialsBase);

    auto privAddrSpace = b.getAttr<gpu::AddressSpaceAttr>(
        gpu::GPUDialect::getPrivateAddressSpace());
    auto accBufType = MemRefType::get({1}, accType, AffineMap{}, privAddrSpace);

    // Compute: grid-stride over this thread's V-groups; for each, K-stripe kSlice
    // accumulating a register-resident vector<V x f32>.
    {
      PatternRewriter::InsertionGuard guard(b);
      auto ifActive = scf::IfOp::create(b, loc, isActive, /*withElse=*/false);
      b.setInsertionPointToStart(ifActive.thenBlock());
      Value tpgC = ConstantIndexOp::create(b, loc, threadsPerGroup);
      Value kEnd = ConstantIndexOp::create(b, loc, K);
      Value nGroupsC = ConstantIndexOp::create(b, loc, nGroups);
      Value rowOff = MulIOp::create(b, loc, kSlice, nPerBlockIdx);
      Value zeroVecAcc = createZeroConstantOp(b, loc, vecAccType);

      auto grpLoop = scf::ForOp::create(b, loc, myGrp0, nGroupsC, grpStrideC);
      {
        PatternRewriter::InsertionGuard cguard(b);
        b.setInsertionPointToStart(grpLoop.getBody());
        Value group = grpLoop.getInductionVar();
        // Local column base of this V-group within the block: group * V.
        Value colBase = MulIOp::create(b, loc, group, vC);
        // Global N base of this group's first column.
        Value nIdx = AddIOp::create(b, loc, nBase, colBase);

        // K-reduction: acc (vector<V x f32>) is the scf.for iter_arg, kept in
        // registers across iterations (no per-iter alloc round-trip).
        auto kLoop = scf::ForOp::create(b, loc, kSlice, kEnd, tpgC,
                                        /*iterArgs=*/ValueRange{zeroVecAcc});
        {
          PatternRewriter::InsertionGuard kguard(b);
          b.setInsertionPointToStart(kLoop.getBody());
          Value kIdx = kLoop.getInductionVar();
          Value accIn = kLoop.getRegionIterArg(0);

          // A is gemm-canonical <G,K,M> with M=1 -> coords (g,k,0). Scalar load
          // through its coordinate view, converted to f32, then splatted to V.
          Value aScalarBuf = GpuAllocOp::create(b, loc, accBufType);
          auto aStoreLoop = TransformingForOp::create(
              b, loc, ArrayRef<ValueRange>{{gIdx, kIdx, zeroIdx}},
              ArrayRef<Attribute>{aTrs}, ArrayRef<int64_t>{1, 1, 1},
              ArrayRef<int64_t>{1, 1, 1}, /*forceUnroll=*/true,
              /*useIndexDiffs=*/true);
          {
            PatternRewriter::InsertionGuard ag(b);
            b.setInsertionPointToStart(aStoreLoop.getBody());
            Value v = InBoundsLoadOp::create(b, loc, elemTypeA, aRaw,
                                             aStoreLoop.getLowerCoords(0));
            Value vf = createTypeConversionOp(b, loc, v, accType);
            InBoundsStoreOp::create(b, loc, vf, aScalarBuf, zeroIdx);
          }
          Value af =
              InBoundsLoadOp::create(b, loc, accType, aScalarBuf, zeroIdx);
          Value aSplat = vector::BroadcastOp::create(b, loc, vecAccType, af);

          // B is <G,K,N> with N minor -> coords (g,k,nBase+group*V). The 1-trip
          // transforming_for with bounds {1,1,V} walks the coordinate view to
          // the group's base lower-coord; the single vector InBoundsLoad reads
          // the V contiguous N elements (one coalesced V*16-bit transaction).
          // Result staged in a private vector<V x f16> buffer.
          auto bVecBufType =
              MemRefType::get({V}, elemTypeB, AffineMap{}, privAddrSpace);
          Value bVecBuf = GpuAllocOp::create(b, loc, bVecBufType);
          auto bStoreLoop = TransformingForOp::create(
              b, loc, ArrayRef<ValueRange>{{gIdx, kIdx, nIdx}},
              ArrayRef<Attribute>{bTrs}, ArrayRef<int64_t>{1, 1, V},
              ArrayRef<int64_t>{1, 1, V}, /*forceUnroll=*/true,
              /*useIndexDiffs=*/true);
          {
            PatternRewriter::InsertionGuard bg(b);
            b.setInsertionPointToStart(bStoreLoop.getBody());
            Value bvecLd = InBoundsLoadOp::create(b, loc, vecBType, bRaw,
                                                  bStoreLoop.getLowerCoords(0));
            InBoundsStoreOp::create(b, loc, bvecLd, bVecBuf, zeroIdx);
          }
          Value bvec =
              InBoundsLoadOp::create(b, loc, vecBType, bVecBuf, zeroIdx);
          Value bvecF = createTypeConversionOp(b, loc, bvec, vecAccType);

          // acc += a_splat * b_vec  (elementwise vector FMA).
          Value prod = MulFOp::create(b, loc, aSplat, bvecF);
          Value next = AddFOp::create(b, loc, accIn, prod);
          scf::YieldOp::create(b, loc, ValueRange{next});
        }

        // partials[kSlice*nPerBlock + group*V .. +V) = this thread's V-wide
        // K-stripe partial, written as ONE contiguous vector store.
        Value accOut = kLoop.getResult(0);
        Value slot = AddIOp::create(b, loc, partialsBaseC,
                                    AddIOp::create(b, loc, rowOff, colBase));
        InBoundsStoreOp::create(b, loc, accOut, ldsResult, slot);
      }
    }

    LDSBarrierOp::create(b, loc);

    // Reduce: threads grid-stride over columns, summing the threadsPerGroup
    // K-stripe partial rows for each, writing the result to ldsResult[column].
    // (One partial row per K-slice; layout [kSlice*nPerBlock + column] unchanged
    // from the compute region, so this is per-column scalar as before.)
    {
      PatternRewriter::InsertionGuard guard(b);
      auto redLoop = scf::ForOp::create(b, loc, tid, nPerBlockC, blockSizeC);
      b.setInsertionPointToStart(redLoop.getBody());
      Value column = redLoop.getInductionVar();
      Value sum = zeroAcc;
      for (int64_t s = 0; s < threadsPerGroup; ++s) {
        Value rowOff =
            ConstantIndexOp::create(b, loc, partialsBase + s * nPerBlock);
        Value slot = AddIOp::create(b, loc, rowOff, column);
        Value pv = InBoundsLoadOp::create(b, loc, accType, ldsResult, slot);
        sum = AddFOp::create(b, loc, sum, pv);
      }
      InBoundsStoreOp::create(b, loc, sum, ldsResult, ValueRange{column});
    }

    // Cooperative drain of the nPerBlock staged columns to global C. Each thread
    // owns iterLen columns (flat = tid*iterLen + iter), gathers them from LDS
    // into a private register buffer, then a single rock.threadwise_write_all
    // streams them to C through a (g_block, n_block, tid, iter) -> (g, m=0, n)
    // view. This is the writeback a regular gemm emits, so linalg-align can fuse
    // the output copy and any trailing elementwise op into it.
    LDSBarrierOp::create(b, loc);

    int64_t iterLen = math_util::integer_divide_ceil(nPerBlock, blockSize);
    auto regType =
        MemRefType::get({iterLen}, destType, AffineMap{}, privAddrSpace);
    Value regBuf = GpuAllocOp::create(b, loc, regType);

    Value iterLenC = ConstantIndexOp::create(b, loc, iterLen);
    Value tidBase = MulIOp::create(b, loc, tid, iterLenC);
    for (int64_t it = 0; it < iterLen; ++it) {
      Value itC = ConstantIndexOp::create(b, loc, it);
      Value flat = AddIOp::create(b, loc, tidBase, itC);
      Value inRange = CmpIOp::create(b, loc, CmpIPredicate::ult, flat,
                                     nPerBlockC);
      // Guard the LDS read so threads owning padding columns don't read OOB.
      auto ifGather = scf::IfOp::create(b, loc, TypeRange{destType}, inRange,
                                        /*withElse=*/true);
      {
        PatternRewriter::InsertionGuard ig(b);
        b.setInsertionPointToStart(ifGather.thenBlock());
        Value v = InBoundsLoadOp::create(b, loc, accType, ldsResult, flat);
        Value vc = createTypeConversionOp(b, loc, v, destType);
        scf::YieldOp::create(b, loc, vc);
        b.setInsertionPointToStart(ifGather.elseBlock());
        scf::YieldOp::create(b, loc, createZeroConstantOp(b, loc, destType));
      }
      InBoundsStoreOp::create(b, loc, ifGather.getResult(0), regBuf, itC);
    }

    // Build the writeback view: upper (g_block, n_block, tid, iter) -> lower
    // C raw <G, M=1, N>. The block owns nPerBlock columns; within it, thread tid
    // register `iter` maps to local column flat = tid*iterLen + iter (valid iff
    // flat < nPerBlock). Stages:
    //   1. (tid,iter) -> flatPad [unmerge, size blockSize*iterLen]; carry n_block
    //   2. flatPad -> ncol [pad to nPerBlock]; the pad invalidates surplus slots
    //   3. (n_block, ncol) -> nFull [unmerge, size nBlocks*nPerBlock]
    //   4. nFull -> gemmN [pad to N]; invalidates columns >= N
    // The Pad transforms generate the validity flags threadwise_write_all uses
    // to skip out-of-range stores.
    int64_t flatPadLen = (int64_t)blockSize * iterLen;
    int64_t nFullLen = nBlocks * nPerBlock;
    ArrayRef<int64_t> cShape = op.getC().getType().getShape();

    TopDownTMBuilder s1(b, {"g_block", "n_block", "tid", "iter"},
                        {G, nBlocks, blockSize, iterLen}, loc);
    s1.passThrough({"gemmG"}, {0}, {"g_block"});
    s1.constDim("gemmM", 1, 0, cShape[1]);
    s1.passThrough({"n_block"}, {2}, {"n_block"});
    s1.unmerge("flatPad", 3, {"tid", "iter"}, {blockSize, iterLen});
    TransformMapAttr s1Attr = s1.get();

    TopDownTMBuilder s2 = TopDownTMBuilder::below(s1, s1Attr);
    s2.passThrough({"gemmG"}, {0}, {"gemmG"});
    s2.passThrough({"gemmM"}, {1}, {"gemmM"});
    s2.passThrough({"n_block"}, {2}, {"n_block"});
    s2.pad({"ncol"}, {3}, {"flatPad"}, {0, flatPadLen - nPerBlock});
    TransformMapAttr s2Attr = s2.get();

    TopDownTMBuilder s3 = TopDownTMBuilder::below(s2, s2Attr);
    s3.passThrough({"gemmG"}, {0}, {"gemmG"});
    s3.passThrough({"gemmM"}, {1}, {"gemmM"});
    s3.unmerge("nFull", 2, {"n_block", "ncol"}, {nBlocks, nPerBlock});
    TransformMapAttr s3Attr = s3.get();

    TopDownTMBuilder s4 = TopDownTMBuilder::below(s3, s3Attr);
    s4.passThrough({"gemmG"}, {0}, {"gemmG"});
    s4.passThrough({"gemmM"}, {1}, {"gemmM"});
    s4.pad({"gemmN"}, {2}, {"nFull"}, {0, nFullLen - N});
    TransformMapAttr s4Attr = s4.get();

    ArrayAttr writeViews = b.getArrayAttr({s1Attr, s2Attr, s3Attr, s4Attr});
    ThreadwiseWriteAllOp::create(
        b, loc, regBuf, op.getC(), writeViews,
        /*extraIndices=*/ValueRange{gIdx, nBlockIdx, tid},
        op.getStoreMethod(), /*forceUnroll=*/true, /*useIndexDiffs=*/true);

    b.eraseOp(op);
    return success();
  }
};
} // namespace

void RockGemvLoweringPass::runOnOperation() {
  MLIRContext *ctx = &getContext();
  ConversionTarget target(*ctx);
  target.addIllegalOp<rock::GridwiseGemvOp>();
  target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });

  RewritePatternSet patterns(ctx);
  patterns.add<GridwiseGemvRewritePattern>(ctx);
  if (failed(applyPartialConversion(getOperation(), target,
                                    std::move(patterns))))
    signalPassFailure();
}
