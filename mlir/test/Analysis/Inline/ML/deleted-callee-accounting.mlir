// RUN: mlir-opt --inline='enable-ml-inliner=release mlir-mlgo-model=_test_inc' %s | FileCheck %s

// @leaf is inlined into @mid and deleted. The call graph still has the edge
// from @mid to @leaf when the advisor moves on to @top, so check that the
// advisor ignores the deleted callee.

// CHECK-NOT: @leaf
// CHECK:     func.func @mid
// CHECK:       arith.muli
// CHECK:     func.func @top
func.func private @leaf(%arg0: i32) -> i32 {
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
