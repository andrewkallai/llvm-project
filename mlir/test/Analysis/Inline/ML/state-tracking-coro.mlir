// Based on llvm/test/Transforms/Coroutines/coro-split-02.ll
// Corosplit will keep f1 and add 3 more functions.
// RUN: mlir-opt --inline='print-inline-advisor=true training-log=/dev/null enable-ml-inliner=development' \
// RUN:   < %s 2>&1 | FileCheck %s
// REQUIRES: have_tflite
//
// CHECK: [MLInlineAdvisor] Nodes: 1 Edges: 0
// CHECK: [MLInlineAdvisor] Nodes: 4 Edges: 0

module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i64 = dense<[32, 64]> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, "dlti.endianness" = "little">, llvm.module_asm = [], llvm.target_triple = ""} {
  llvm.func @malloc(i64) -> !llvm.ptr
  llvm.func @print(i32)
  llvm.func @a() attributes {passthrough = ["presplitcoroutine"]} {
    %0 = llvm.mlir.constant(1 : i32) : i32
    %1 = llvm.mlir.constant(0 : i32) : i32
    %2 = llvm.mlir.zero : !llvm.ptr
    %3 = llvm.mlir.constant(16 : i64) : i64
    %4 = llvm.mlir.constant(false) : i1
    %5 = llvm.mlir.none : token
    %6 = llvm.alloca %0 x !llvm.struct<"struct.lean_future<int>::Awaiter", (i32, struct<"struct.std::coroutine_handle.0", (struct<"struct.std::coroutine_handle", (ptr)>)>)> {alignment = 8 : i64} : (i32) -> !llvm.ptr
    %7 = llvm.alloca %0 x i32 {alignment = 4 : i64} : (i32) -> !llvm.ptr
    %8 = llvm.intr.coro.id %1, %2, %2, %2 : (i32, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> token
    %9 = llvm.call @malloc(%3) : (i64) -> !llvm.ptr
    %10 = llvm.intr.coro.begin %8, %9 : (token, !llvm.ptr) -> !llvm.ptr
    %11 = llvm.intr.coro.save %2 : (!llvm.ptr) -> token
    %12 = llvm.intr.coro.suspend %11, %4 : i8
    llvm.switch %12 : i8, ^bb2 [
      0: ^bb1,
      1: ^bb2
    ]
  ^bb1:  // pred: ^bb0
    %13 = llvm.intr.coro.save %2 : (!llvm.ptr) -> token
    %14 = llvm.load %6 <alignment = 4> : !llvm.ptr -> i32
    llvm.intr.lifetime.start %7 : !llvm.ptr
    %15 = llvm.load %7 <alignment = 4> : !llvm.ptr -> i32
    llvm.call @print(%15) : (i32) -> ()
    llvm.intr.lifetime.end %7 : !llvm.ptr
    llvm.call @print(%14) : (i32) -> ()
    llvm.br ^bb2
  ^bb2:  // 3 preds: ^bb0, ^bb0, ^bb1
    %16 = llvm.intr.coro.end %2, %4, %5 : (!llvm.ptr, i1, token) -> !llvm.void
    llvm.return
  }
  llvm.func local_unnamed_addr @"\01??2@YAPEAX_K@Z"(i64) -> (!llvm.ptr {llvm.noalias, llvm.nonnull})
  llvm.func @"\01?puts@@YAXZZ"(...)
  llvm.func local_unnamed_addr @"\01??3@YAXPEAX@Z"(!llvm.ptr)
}
