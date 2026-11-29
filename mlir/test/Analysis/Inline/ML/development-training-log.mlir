// Test that we can produce a log if we have or do not have a model, in development mode.
// REQUIRES: have_tflite
// Generate mock model
// RUN: rm -rf %t_savedmodel %t
// RUN: %python %S/../../../../../llvm/lib/Analysis/models/gen-inline-oz-test-model.py %t_savedmodel
// RUN: %python %S/../../../../../llvm/lib/Analysis/models/saved-model-to-tflite.py %t_savedmodel %t
//
// RUN: mlir-opt --inline='enable-ml-inliner=development training-log=%t4 ml-inliner-model-under-training=%t' < %s
// RUN: %python %S/../../../../../llvm/lib/Analysis/models/log_reader.py %t4 | FileCheck %s --check-prefix=NOREWARD
// RUN: mlir-opt --inline='enable-ml-inliner=development training-log=%t5' < %s
// RUN: %python %S/../../../../../llvm/lib/Analysis/models/log_reader.py %t5 | FileCheck %s --check-prefix=NOREWARD

module attributes {dlti.dl_spec = #dlti.dl_spec<i64 = dense<64> : vector<2xi64>, f80 = dense<128> : vector<2xi64>, !llvm.ptr = dense<64> : vector<4xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, "dlti.endianness" = "little", "dlti.mangling_mode" = "e", "dlti.legal_int_widths" = array<i32: 8, 16, 32, 64>, "dlti.stack_alignment" = 128 : i64>, llvm.ident = "clang version 7.0.0-6 (tags/RELEASE_700/final)", llvm.module_asm = [], llvm.target_triple = "x86_64-pc-linux-gnu"} {
  llvm.module_flags [#llvm.mlir.module_flag<error, "wchar_size", 4 : i32>]
  llvm.func @f1(i32) -> i32
  llvm.func @f2(i32) -> i32
  llvm.func @branches(%arg0: i32) -> i32 attributes {dso_local} {
    %0 = llvm.mlir.constant(3 : i32) : i32
    %1 = llvm.icmp "slt" %arg0, %0 : i32
    llvm.cond_br %1, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    %2 = llvm.call @f1(%arg0) : (i32) -> i32
    llvm.br ^bb3(%2 : i32)
  ^bb2:  // pred: ^bb0
    %3 = llvm.call @f2(%arg0) : (i32) -> i32
    llvm.br ^bb3(%3 : i32)
  ^bb3(%4: i32):  // 2 preds: ^bb1, ^bb2
    llvm.return %4 : i32
  }
  llvm.func @top() -> i32 attributes {dso_local} {
    %0 = llvm.mlir.constant(2 : i32) : i32
    %1 = llvm.call @branches(%0) : (i32) -> i32
    llvm.return %1 : i32
  }
}

// Check we produce a log that has inlining decisions and rewards.
// CHECK-NOT:        fake_extra_output:
// EXTRA-OUTPUTS:    fake_extra_output: {{[0-9]+}}
// CHECK:            inlining_decision: 1
// CHECK:            delta_size: 0
// NOREWARD-NOT:     delta_size:
