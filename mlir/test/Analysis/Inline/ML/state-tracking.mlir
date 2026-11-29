// RUN: mlir-opt --inline='print-inline-advisor=true training-log=/dev/null enable-ml-inliner=development' \
// RUN:   -keep-inline-advisor-for-printing < %s 2>&1 | FileCheck %s
// REQUIRES: have_tflite
//
// CHECK: [MLInlineAdvisor] Nodes: 3 Edges: 1

module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i64 = dense<[32, 64]> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, "dlti.endianness" = "little">, llvm.module_asm = [], llvm.target_triple = ""} {
  llvm.func @f1() -> i32
  llvm.func @f2() -> i32 {
    %0 = llvm.mlir.constant(1 : i32) : i32
    llvm.return %0 : i32
  }
  llvm.func @f3() -> i32 attributes {no_inline} {
    %0 = llvm.mlir.constant(2 : i32) : i32
    llvm.return %0 : i32
  }
  llvm.func @f4() -> i32 {
    %0 = llvm.call @f1() : () -> i32
    %1 = llvm.call @f2() : () -> i32
    %2 = llvm.call @f3() : () -> i32
    %3 = llvm.add %0, %1 : i32
    %4 = llvm.add %3, %2 : i32
    llvm.return %4 : i32
  }
}
