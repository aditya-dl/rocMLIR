// an M=1 gemm with general params lowers to rock.gridwise_gemv (zero-pad
// decode GEMV), NOT rock.gridwise_gemm, and the M dim is NOT padded.

// RUN: rocmlir-opt -rock-gemm-to-gridwise -mlir-print-local-scope %s | FileCheck %s

#general_gemm_params_m1 = #rock.general_gemm_params<blockSize = 64, kPerBlock = 16, mPerBlock = 32, nPerBlock = 64, kPerThread = 1, mPerThread = 2, nPerThread = 2, kpack = 1, splitKFactor = 1, scheduleVersion = 1, outputSwizzle = 2>

// CHECK-LABEL: func.func @gemv_m1_decode
// CHECK-SAME: (%[[a:.*]]: memref<1x1536x1xf16>, %[[b:.*]]: memref<1x1536x8960xf16>, %[[c:.*]]: memref<1x1x8960xf16>)
func.func @gemv_m1_decode(%a: memref<1x1536x1xf16>, %b: memref<1x1536x8960xf16>, %c: memref<1x1x8960xf16>) attributes {rock.arch = "amdgcn-amd-amdhsa:gfx1201"} {
  // No M padding (M stays 1, only N is tiled by the grid).
  // CHECK-NOT: rock.gridwise_gemm %
  // CHECK: rock.gridwise_gemv %[[c]] = %[[a]] * %[[b]]
  rock.gemm %c = tr %a * %b features = none storeMethod = set {
    gridSize = 0 : i32,
    params = #general_gemm_params_m1
  } : memref<1x1x8960xf16> = memref<1x1536x1xf16> * memref<1x1536x8960xf16>
  func.return
}
