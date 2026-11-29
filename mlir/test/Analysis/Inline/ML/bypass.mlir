// REQUIRES: have_tflite
// RUN: rm -rf %t.runfiles %t.tflite %t.model_out
// RUN: mkdir %t.runfiles
// RUN: cp %S/../../../../../llvm/lib/Analysis/models/gen-inline-oz-test-model.py %t.runfiles
// RUN: cp %S/../../../../../llvm/lib/Analysis/models/saved-model-to-tflite.py %t.runfiles
// RUN: %python %t.runfiles/gen-inline-oz-test-model.py %t.model_out never
// RUN: %python %t.runfiles/saved-model-to-tflite.py %t.model_out %t.tflite

// When running O2, we expect both callers to inline callee.
// RUN: mlir-opt < %s --inline='inlining-threshold=0' | FileCheck %s --check-prefixes=O2-HOT,O2-COLD

// The ML model we use always blocks inlining (by construction)
// RUN: mlir-opt < %s --inline='inlining-threshold=0 enable-ml-inliner=development ml-inliner-model-under-training=%t.tflite' | FileCheck %s --check-prefixes=ML-HOT,ML-COLD

// When bypassing ML for non-cold callers, the hot caller will have its callee inlined, but the cold one won't
// RUN: mlir-opt < %s --inline='inlining-threshold=0 enable-ml-inliner=development ml-inliner-model-under-training=%t.tflite ml-inliner-skip-policy=if-caller-not-cold' | FileCheck %s --check-prefixes=O2-HOT,ML-COLD

module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i64 = dense<[32, 64]> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, "dlti.endianness" = "little">, llvm.module_asm = [], llvm.target_triple = ""} {
  llvm.module_flags [#llvm.mlir.module_flag<error, "ProfileSummary", #llvm.profile_summary<format = SampleProfile, total_count = 10000, max_count = 1000, max_internal_count = 1, max_function_count = 1000, num_counts = 3, num_functions = 3, detailed_summary = <cut_off = 10000, min_count = 100, num_counts = 1>, <cut_off = 999000, min_count = 100, num_counts = 1>, <cut_off = 999999, min_count = 1, num_counts = 2>>>]
  llvm.func @extern()
  llvm.func @callee(%arg0: i32) -> i32 {
    %0 = llvm.mlir.constant(1 : i32) : i32
    %1 = llvm.add %arg0, %0 : i32
    %2 = llvm.add %1, %0 : i32
    %3 = llvm.add %2, %0 : i32
    llvm.call @extern() : () -> ()
    llvm.call @extern() : () -> ()
    llvm.return %3 : i32
  }
  llvm.func @hot_caller(%arg0: i32) -> i32 attributes {function_entry_count = #llvm.function_entry_count<entry_count = 300>} {
    %0 = llvm.call @callee(%arg0) : (i32) -> i32
    llvm.return %0 : i32
  }
  llvm.func @cold_caller(%arg0: i32) -> i32 attributes {function_entry_count = #llvm.function_entry_count<entry_count = 1>} {
    %0 = llvm.call @callee(%arg0) : (i32) -> i32
    llvm.return %0 : i32
  }
}

// O2-HOT-LABEL: @hot_caller
// O2-HOT-NOT: call i32 @callee
// O2-HOT: call void @extern
// O2-HOT-NEXT: call void @extern
// O2-HOT-NEXT: ret
// O2-COLD-LABEL: @cold_caller
// O2-COLD-NOT: call i32 @callee
// O2-COLD: call void @extern
// O2-COLD-NEXT: call void @extern
// O2-COLD-NEXT: ret

// ML-HOT-LABEL: @hot_caller
// ML-HOT-NEXT: call i32 @callee
// ML-COLD-LABEL: @cold_caller
// ML-COLD-NEXT: call i32 @callee