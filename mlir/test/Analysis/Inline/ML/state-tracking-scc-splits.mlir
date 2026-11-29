// Based on llvm/test/Other/cgscc-iterate-function-mutation.ll
// RUN: mlir-opt --inline='print-inline-advisor=true enable-ml-inliner=development training-log=/dev/null' \
// RUN:   < %s 2>&1 | FileCheck %s
// REQUIRES: have_tflite
//
// CHECK: [MLInlineAdvisor] Nodes: 36 Edges: 0

// The @test1_* set of functions checks that when we mutate functions with
// simplifycfg to delete call edges and this ends up splitting both the SCCs
// and the RefSCCs that those functions are in, we re-run the CGSCC passes to
// observe the refined call graph structure.


module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr = dense<64> : vector<4xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, i64 = dense<[32, 64]> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, "dlti.endianness" = "little">, llvm.module_asm = [], llvm.target_triple = ""} {
  llvm.func @readnone() attributes {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>, passthrough = ["nofree", "nosync"]}
  llvm.func @unknown()
  llvm.func @reference_function_pointer(!llvm.ptr) attributes {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>, passthrough = ["nofree", "nosync"]}
  llvm.func @test1_a() {
    llvm.call @test1_b1() : () -> ()
    llvm.call @test1_b2() : () -> ()
    llvm.call @test1_b3() : () -> ()
    llvm.call @test1_b4() : () -> ()
    llvm.return
  }
  llvm.func @test1_b1() {
    llvm.call @readnone() {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>} : () -> ()
    llvm.return
  }
  llvm.func @test1_b2() {
    %0 = llvm.mlir.constant(false) : i1
    llvm.call @readnone() {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>} : () -> ()
    llvm.cond_br %0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    llvm.call @test1_a() : () -> ()
    llvm.br ^bb2
  ^bb2:  // 2 preds: ^bb0, ^bb1
    llvm.return
  }
  llvm.func @test1_b3() {
    %0 = llvm.mlir.constant(false) : i1
    llvm.call @unknown() : () -> ()
    llvm.cond_br %0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    llvm.call @test1_a() : () -> ()
    llvm.br ^bb2
  ^bb2:  // 2 preds: ^bb0, ^bb1
    llvm.return
  }
  llvm.func @test1_b4() {
    %0 = llvm.mlir.constant(false) : i1
    llvm.call @readnone() {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>} : () -> ()
    llvm.cond_br %0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    llvm.call @test1_a() : () -> ()
    llvm.br ^bb2
  ^bb2:  // 2 preds: ^bb0, ^bb1
    llvm.return
  }
  llvm.func @test2_a() {
    llvm.call @test2_b1() : () -> ()
    llvm.call @test2_b2() : () -> ()
    llvm.call @test2_b3() : () -> ()
    llvm.call @test2_b4() : () -> ()
    llvm.return
  }
  llvm.func @test2_b1() {
    llvm.call @readnone() {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>} : () -> ()
    llvm.return
  }
  llvm.func @test2_b2() {
    %0 = llvm.mlir.addressof @test2_a : !llvm.ptr
    %1 = llvm.mlir.constant(false) : i1
    llvm.call @reference_function_pointer(%0) {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>} : (!llvm.ptr) -> ()
    llvm.cond_br %1, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    llvm.call @test2_a() : () -> ()
    llvm.br ^bb2
  ^bb2:  // 2 preds: ^bb0, ^bb1
    llvm.return
  }
  llvm.func @test2_b3() {
    %0 = llvm.mlir.addressof @test2_a : !llvm.ptr
    %1 = llvm.mlir.constant(false) : i1
    llvm.call @reference_function_pointer(%0) {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>} : (!llvm.ptr) -> ()
    llvm.call @unknown() : () -> ()
    llvm.cond_br %1, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    llvm.call @test2_a() : () -> ()
    llvm.br ^bb2
  ^bb2:  // 2 preds: ^bb0, ^bb1
    llvm.return
  }
  llvm.func @test2_b4() {
    %0 = llvm.mlir.addressof @test2_a : !llvm.ptr
    %1 = llvm.mlir.constant(false) : i1
    llvm.call @reference_function_pointer(%0) {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>} : (!llvm.ptr) -> ()
    llvm.cond_br %1, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    llvm.call @test2_a() : () -> ()
    llvm.br ^bb2
  ^bb2:  // 2 preds: ^bb0, ^bb1
    llvm.return
  }
  llvm.func @test3_a() {
    llvm.call @test3_b11() : () -> ()
    llvm.call @test3_b21() : () -> ()
    llvm.call @test3_b31() : () -> ()
    llvm.call @test3_b41() : () -> ()
    llvm.return
  }
  llvm.func @test3_b11() {
    llvm.call @test3_b12() : () -> ()
    llvm.return
  }
  llvm.func @test3_b12() {
    llvm.call @test3_b13() : () -> ()
    llvm.return
  }
  llvm.func @test3_b13() {
    llvm.call @readnone() {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>} : () -> ()
    llvm.return
  }
  llvm.func @test3_b21() {
    llvm.call @test3_b22() : () -> ()
    llvm.return
  }
  llvm.func @test3_b22() {
    llvm.call @test3_b23() : () -> ()
    llvm.return
  }
  llvm.func @test3_b23() {
    %0 = llvm.mlir.constant(false) : i1
    llvm.call @readnone() {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>} : () -> ()
    llvm.cond_br %0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    llvm.call @test3_a() : () -> ()
    llvm.br ^bb2
  ^bb2:  // 2 preds: ^bb0, ^bb1
    llvm.return
  }
  llvm.func @test3_b31() {
    llvm.call @test3_b32() : () -> ()
    llvm.return
  }
  llvm.func @test3_b32() {
    llvm.call @test3_b33() : () -> ()
    llvm.return
  }
  llvm.func @test3_b33() {
    %0 = llvm.mlir.constant(false) : i1
    llvm.call @unknown() : () -> ()
    llvm.cond_br %0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    llvm.call @test3_a() : () -> ()
    llvm.br ^bb2
  ^bb2:  // 2 preds: ^bb0, ^bb1
    llvm.return
  }
  llvm.func @test3_b41() {
    llvm.call @test3_b42() : () -> ()
    llvm.return
  }
  llvm.func @test3_b42() {
    llvm.call @test3_b43() : () -> ()
    llvm.return
  }
  llvm.func @test3_b43() {
    %0 = llvm.mlir.constant(false) : i1
    llvm.call @readnone() {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>} : () -> ()
    llvm.cond_br %0, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    llvm.call @test3_a() : () -> ()
    llvm.br ^bb2
  ^bb2:  // 2 preds: ^bb0, ^bb1
    llvm.return
  }
  llvm.func @test4_a() {
    llvm.call @test4_b11() : () -> ()
    llvm.call @test4_b21() : () -> ()
    llvm.call @test4_b31() : () -> ()
    llvm.call @test4_b41() : () -> ()
    llvm.return
  }
  llvm.func @test4_b11() {
    llvm.call @test4_b12() : () -> ()
    llvm.return
  }
  llvm.func @test4_b12() {
    llvm.call @test4_b13() : () -> ()
    llvm.return
  }
  llvm.func @test4_b13() {
    llvm.call @readnone() {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>} : () -> ()
    llvm.return
  }
  llvm.func @test4_b21() {
    llvm.call @test4_b22() : () -> ()
    llvm.return
  }
  llvm.func @test4_b22() {
    llvm.call @test4_b23() : () -> ()
    llvm.return
  }
  llvm.func @test4_b23() {
    %0 = llvm.mlir.addressof @test4_a : !llvm.ptr
    %1 = llvm.mlir.constant(false) : i1
    llvm.call @reference_function_pointer(%0) {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>} : (!llvm.ptr) -> ()
    llvm.cond_br %1, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    llvm.call @test4_a() : () -> ()
    llvm.br ^bb2
  ^bb2:  // 2 preds: ^bb0, ^bb1
    llvm.return
  }
  llvm.func @test4_b31() {
    llvm.call @test4_b32() : () -> ()
    llvm.return
  }
  llvm.func @test4_b32() {
    llvm.call @test4_b33() : () -> ()
    llvm.return
  }
  llvm.func @test4_b33() {
    %0 = llvm.mlir.addressof @test4_a : !llvm.ptr
    %1 = llvm.mlir.constant(false) : i1
    llvm.call @reference_function_pointer(%0) {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>} : (!llvm.ptr) -> ()
    llvm.call @unknown() : () -> ()
    llvm.cond_br %1, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    llvm.call @test4_a() : () -> ()
    llvm.br ^bb2
  ^bb2:  // 2 preds: ^bb0, ^bb1
    llvm.return
  }
  llvm.func @test4_b41() {
    llvm.call @test4_b42() : () -> ()
    llvm.return
  }
  llvm.func @test4_b42() {
    llvm.call @test4_b43() : () -> ()
    llvm.return
  }
  llvm.func @test4_b43() {
    %0 = llvm.mlir.addressof @test4_a : !llvm.ptr
    %1 = llvm.mlir.constant(false) : i1
    llvm.call @reference_function_pointer(%0) {memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = none, errnoMem = none, targetMem0 = none, targetMem1 = none>} : (!llvm.ptr) -> ()
    llvm.cond_br %1, ^bb1, ^bb2
  ^bb1:  // pred: ^bb0
    llvm.call @test4_a() : () -> ()
    llvm.br ^bb2
  ^bb2:  // 2 preds: ^bb0, ^bb1
    llvm.return
  }
}
