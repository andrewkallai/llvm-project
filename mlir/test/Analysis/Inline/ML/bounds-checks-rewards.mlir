// Test behavior when inlining policy grows size out of control.
// In all cases, the end result is the same: mandatory inlinings must happen.
// Also in all cases, we don't record the mandatory inlining (there's nothing to
// learn from it).
// However, when we discover we 'trip' over the artificially-low size increase 
// factor, we penalize the 'bad' decision.
// REQUIRES: have_tflite
//
// Generate mock model
// RUN: rm -rf %t
// RUN: rm -rf %t_savedmodel
// RUN: %python %S/../../../../../llvm/lib/Analysis/models/gen-inline-oz-test-model.py %t_savedmodel
// RUN: %python %S/../../../../../llvm/lib/Analysis/models/saved-model-to-tflite.py %t_savedmodel %t
//
// When the bounds are very wide ("no bounds"), all inlinings happen.
// RUN: mlir-opt --inline='enable-ml-inliner=development ml-inliner-model-under-training=%t ml-advisor-size-increase-threshold=10.0 training-log=%t1' < %s | FileCheck %s --check-prefixes=NOBOUNDS-OUT,CHECK
// RUN: %python %S/../../../../../llvm/lib/Analysis/models/log_reader.py %t1 | FileCheck %s --check-prefix=NOBOUNDS
//
// When the bounds are very restrictive, the first inlining happens but it's
// considered as "bad" (since it trips over the bounds) and its reward is a
// penalty. However, the mandatory inlining, which is considered next, happens.
// No other inlinings happend.
// RUN: mlir-opt --inline='enable-ml-inliner=development ml-inliner-model-under-training=%t ml-advisor-size-increase-threshold=1.0 training-log=%t2' < %s | FileCheck %s --check-prefixes=BOUNDS-OUT,CHECK
// RUN: %python %S/../../../../../llvm/lib/Analysis/models/log_reader.py %t2 | FileCheck %s --check-prefix=BOUNDS
//
// With more restrictive bounds, the first inlining happens and is OK. The
// mandatory inlining happens next, and it trips over the bounds, which then
// forces no further inlinings.
// RUN: mlir-opt --inline='enable-ml-inliner=development ml-inliner-model-under-training=%t ml-advisor-size-increase-threshold=1.2 training-log=%t3' < %s | FileCheck %s --check-prefixes=RELAXED-BOUNDS-OUT,CHECK
// RUN: %python %S/../../../../../llvm/lib/Analysis/models/log_reader.py %t3 | FileCheck %s --check-prefix=RELAXED-BOUNDS

module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr<270> = dense<32> : vector<4xi64>, !llvm.ptr<271> = dense<32> : vector<4xi64>, !llvm.ptr<272> = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, f80 = dense<128> : vector<2xi64>, !llvm.ptr = dense<64> : vector<4xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, "dlti.endianness" = "little", "dlti.mangling_mode" = "e", "dlti.legal_int_widths" = array<i32: 8, 16, 32, 64>, "dlti.stack_alignment" = 128 : i64>, llvm.module_asm = [], llvm.target_triple = "x86_64-grtev4-linux-gnu"} {
  llvm.func @f1() -> i64
  llvm.func @may_not_be_inlined() -> i64 {
    %0 = llvm.mlir.constant(13 : i64) : i64
    %1 = llvm.call @f1() : () -> i64
    %2 = llvm.add %0, %1 : i64
    llvm.return %2 : i64
  }
  llvm.func @must_be_inlined() -> i64 attributes {always_inline} {
    %0 = llvm.mlir.constant(13 : i64) : i64
    %1 = llvm.call @may_not_be_inlined() : () -> i64
    %2 = llvm.add %0, %1 : i64
    llvm.return %2 : i64
  }
  llvm.func @top() -> i64 {
    %0 = llvm.call @must_be_inlined() : () -> i64
    %1 = llvm.call @may_not_be_inlined() : () -> i64
    %2 = llvm.call @may_not_be_inlined() : () -> i64
    %3 = llvm.add %0, %1 : i64
    %4 = llvm.add %2, %3 : i64
    llvm.return %4 : i64
  }
}

// NOBOUNDS: observation: 0
// NOBOUNDS: inlining_decision: 1
// RELAXED-BOUNDS: inlining_decision: 1
// BOUNDS: inlining_decision: 1
// NOBOUNDS: observation: 1
// BOUNDS-NOT: observation: 1
// RELAXED-BOUNDS: observation: 1
// NOBOUNDS: inlining_decision: 1
// NOBOUNDS: observation: 2
// NOBOUNDS: inlining_decision
// RELAXED-BOUNDS-NOT: observation: 2

// CHECK-LABEL: @top
// must_be_inlined must always be inlined, so we won't find a call to it in @top()
// CHECK-NOT: call i64 @must_be_inlined
// @some-function isn't mandatory, and when we set the increase threshold too low,
// it won't be inlined.
// NOBOUNDS-OUT-NOT: @may_not_be_inlined
// RELAXED-BOUNDS-OUT: call i64 @may_not_be_inlined
// BOUNDS-OUT: call i64 @may_not_be_inlined