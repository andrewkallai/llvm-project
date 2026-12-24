// RUN: mlir-opt --inline='enable-ml-inliner=release mlir-mlgo-model=_test_inc mandatory-inlining-first=true' %s | FileCheck %s

// @leaf is inlined and deleted by the mandatory run. The second run uses the
// same call graph, so check that it doesn't access the deleted callee.

// CHECK-NOT: @leaf
// CHECK:     func.func @mid
// CHECK-NEXT:  arith.muli
// CHECK:     func.func @top
func.func private @leaf(%arg0: i32) -> i32 attributes {passthrough = ["alwaysinline"]} {
  %0 = arith.muli %arg0, %arg0 : i32
  return %0 : i32
}
func.func @mid(%arg0: i32) -> i32 {
  %0 = call @leaf(%arg0) : (i32) -> i32
  return %0 : i32
}
func.func @top(%arg0: i32) -> i32 {
  %0 = call @mid(%arg0) : (i32) -> i32
  return %0 : i32
}
