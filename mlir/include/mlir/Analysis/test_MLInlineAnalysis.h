//===- MLInlineAdvisor.h - ML - based InlineAdvisor factories ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// #ifndef LLVM_ANALYSIS_MLINLINEADVISOR_H
// #define LLVM_ANALYSIS_MLINLINEADVISOR_H
#ifndef MLIR_ANALYSIS_MLINLINEADVISOR_H
#define MLIR_ANALYSIS_MLINLINEADVISOR_H

#include "llvm/Analysis/FunctionPropertiesAnalysis.h"
#include "llvm/Analysis/InlineAdvisor.h"
#include "llvm/Analysis/LazyCallGraph.h"
// #include "llvm/Analysis/MLModelRunner.h"
#include "llvm/IR/PassManager.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Interfaces/CallInterfaces.h"
// #include "mlir/Pass/PassManager.h"
#include "mlir/Pass/AnalysisManager.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Analysis/CallGraph.h"
#include "mlir/Analysis/MLModelRunner.h"
#include "mlir/Transforms/Inliner.h"
#include "mlir/Analysis/AnalysisOptions.h"
#include "mlir/IR/Remarks.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/CastInterfaces.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/MemorySlotInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"





#include <map>
#include <memory>
#include <optional>

// namespace llvm {
namespace mlir {
struct AnalysisOptions;
class DiagnosticInfoOptimizationBase;
class MLInlineAdvisor;
class MLInlineAdvice;
class ProfileSummaryInfo;

// extern const char *const DecisionName;
// extern const llvm::TensorSpec InlineDecisionSpec;
// extern const char *const DefaultDecisionName;
// extern const llvm::TensorSpec DefaultDecisionSpec;
// extern const char *const RewardName;
void registerMLInlineAdvisorCLOptions();
enum class EmitCModelChoice {
  Default,
#define MLGO_MODEL(CLASS_NAME, CLI_FLAG) CLASS_NAME,
// #include "mlir/Analysis/InlinerModels.def"
#include "llvm/Analysis/InlinerModels.def"
};

class MLInlineAnalysis {
public:
  MLInlineAnalysis(Operation *op, AnalysisManager &AM);

  ~MLInlineAnalysis() = default;

  bool getMLInlineAdvisorDecision(Operation *op, AnalysisManager &AM);

  // std::function<std::unique_ptr<MLInlineAdvisor>(bool)>
  // std::unique_ptr<MLInlineAdvisor>
  void
  getReleaseModeAdvisorFunction(EmitCModelChoice model, std::function<bool(const Inliner::ResolvedCall &)> getDefaultAdvice,
    bool printInlineAdvisor, AnalysisOptions Opts);

  // std::function<std::unique_ptr<MLInlineAdvisor>(bool)>
  // std::unique_ptr<MLInlineAdvisor>
  void
  getDevelopmentModeAdvisorFunction(EmitCModelChoice model, std::function<bool(const Inliner::ResolvedCall &)> getDefaultAdvice,
    bool printInlineAdvisor, AnalysisOptions Opts);

  void setMLInlineAdvisor(std::unique_ptr<MLInlineAdvisor> mlInlineAdvisor){ advisor = std::move(mlInlineAdvisor); }
  MLInlineAdvisor *getMLInlineAdvisor(){ return advisor.get(); }

  // void setMLInlineAdvice(std::unique_ptr<MLInlineAdvice> mlInlineAdvice){ advice = std::move(mlInlineAdvice); }
  // MLInlineAdvice *getMLInlineAdvice(){ return advice.get(); }



  void setMLInlineAdvice(std::unique_ptr<MLInlineAdvice> mlInlineAdvice) {
    advice = std::move(mlInlineAdvice);
  }
  std::unique_ptr<MLInlineAdvice> &getMLInlineAdvice() { return advice; }

  void setPrintInlineAdvisor(bool printAdvisor) {
    printInlineAdvisor = printAdvisor;
  }

  bool getPrintInlineAdvisor() const {
    return printInlineAdvisor;
  }

private:
  Operation *moduleOp;
  AnalysisManager AM;
  std::unique_ptr<MLInlineAdvisor> advisor;
  std::unique_ptr<MLInlineAdvice> advice;
  bool printInlineAdvisor = false;
};

class MLInlineAdvisor {
public:
/*HERE*/
  MLInlineAdvisor(Operation *moduleOp, AnalysisManager &AM,
                  std::function<std::unique_ptr<MLModelRunner>(
                      const std::vector<llvm::TensorSpec> &)>
                      GetModelRunner,
                      std::function<bool(const Inliner::ResolvedCall &)> getDefaultAdvice);
                  // bool getDefaultAdvice);

  // ~MLInlineAdvisor() = default;
  virtual ~MLInlineAdvisor() = default;
  // ~MLInlineAdvisor() override = default;

  // void onPassEntry(llvm::LazyCallGraph::SCC *SCC);
  // void onPassExit(llvm::LazyCallGraph::SCC *SCC);
  void onPassEntry(llvm::ArrayRef<CallGraphNode *> curSCC);
  void onPassExit(llvm::ArrayRef<CallGraphNode *> curSCC);

  /// Switch to `NewCG`, built after an inliner run erased dead callables. The
  /// previous call graph must still be alive. Initial function levels are kept,
  /// and the module-wide features are recomputed.
  void updateCallGraph(CallGraph &NewCG);

  // int64_t getIRSize(Function &F) const {
  int64_t getIRSize(FunctionOpInterface &F) const {
    return getCachedFPI(F).TotalInstructionCount;
  }
  void onSuccessfulInlining(const MLInlineAdvice &Advice,
                            bool CalleeWasDeleted);

  bool isForcedToStop() const { return ForceStop; }
  // int64_t getLocalCalls(Function &F);
  int64_t getLocalCalls(FunctionOpInterface &F);
  const MLModelRunner &getModelRunner() const { return *ModelRunner; }
  // llvm::FunctionPropertiesInfo &getCachedFPI(FunctionOpInterface &) const;
  llvm::FunctionPropertiesInfo &getCachedFPI(FunctionOpInterface) const;
  const std::vector<llvm::TensorSpec> &getFeatureMap() const { return FeatureMap; };
  static const std::vector<llvm::TensorSpec> &getInitialFeatureMap();
  
  std::unique_ptr<MLInlineAdvisor>
  getReleaseModeAdvisor(Operation *moduleOp, AnalysisManager &AM,
                      std::function<bool(const Inliner::ResolvedCall &)> getDefaultAdvice);
                      //  AnalysisOptions Opts);
                      // bool defaultAdvice);


  // std::unique_ptr<MLInlineAdvisor>
  // getReleaseModeAdvisor(Operation *moduleOp, AnalysisManager &AM,
  //                     std::function<bool(const Inliner::ResolvedCall &)> getDefaultAdvice);

  std::unique_ptr<MLInlineAdvice> getAdvice(const Inliner::ResolvedCall &resolvedCall,
                                          bool MandatoryOnly = false);

  void print(raw_ostream &OS) const;
  SymbolTableCollection &advisorSymbolTable;

  // Using std::map to benefit from its iterator / reference non-invalidating
  // semantics, which make it easy to use `getCachedFPI` results from multiple
  // calls without needing to copy to avoid invalidation effects.
  mutable std::map<Operation *, llvm::FunctionPropertiesInfo> FPICache;

protected:
  Operation *moduleOp;
  AnalysisManager AM;
  // std::unique_ptr<InlineAdvice> getAdviceImpl(CallBase &CB) override;
  std::unique_ptr<MLInlineAdvice> getAdviceImpl(const Inliner::ResolvedCall &resolvedCall);

  // std::unique_ptr<InlineAdvice> getMandatoryAdvice(CallBase &CB,
  std::unique_ptr<MLInlineAdvice> getMandatoryAdvice(CallOpInterface CB,
                                                   bool Advice);

  virtual std::unique_ptr<MLInlineAdvice> getMandatoryAdviceImpl(CallOpInterface &CB);

  enum class MandatoryInliningKind { NotMandatory, Always, Never };

  static MandatoryInliningKind getMandatoryKind(CallOpInterface &CB,
                                                AnalysisManager &am);


  virtual std::unique_ptr<MLInlineAdvice>
  // getAdviceFromModel(CallOpInterface CB);
  getAdviceFromModel(const Inliner::ResolvedCall &resolvedCall);
  // getAdviceFromModel(CallBase &CB, OptimizationRemarkEmitter &ORE);

  // Get the initial 'level' of the function, or 0 if the function has been
  // introduced afterwards.
  // TODO: should we keep this updated?
  // unsigned getInitialFunctionLevel(const Function &F) const;
  unsigned getInitialFunctionLevel(FunctionOpInterface F) const;

  const AnalysisOptions &Opts;
  std::unique_ptr<MLModelRunner> ModelRunner;
  // std::function<bool(CallBase &)> GetDefaultAdvice;
  // bool defaultAdvice;
  std::vector<llvm::TensorSpec> FeatureMap;

  std::function<bool(const Inliner::ResolvedCall &)> getDefaultAdvice;



private:
  int64_t getModuleIRSize() const;
  std::unique_ptr<MLInlineAdvice>
  getSkipAdviceIfUnreachableCallsite(CallOpInterface CB);
  // getSkipAdviceIfUnreachableCallsite(CallBase &CB);


  // llvm::LazyCallGraph &CG;
  CallGraph *CG;

  int64_t NodeCount = 0;
  int64_t EdgeCount = 0;
  int64_t EdgesOfLastSeenNodes = 0;
  // const bool UseIR2Vec;

  // std::map<const llvm::LazyCallGraph::Node *, unsigned> FunctionLevels;
  llvm::DenseMap<CallGraphNode *, unsigned> FunctionLevels;

  const int32_t InitialIRSize = 0;
  int32_t CurrentIRSize = 0;
  // llvm::SmallPtrSet<const llvm::LazyCallGraph::Node *, 1> NodesInLastSCC;
  llvm::SmallPtrSet<const CallGraphNode *, 1> NodesInLastSCC;
  llvm::SmallPtrSet<CallGraphNode *, 8> DeadCallGraphNodes;
  // DenseSet<const llvm::LazyCallGraph::Node *> AllNodes;
  llvm::DenseSet<CallGraphNode *> AllNodes;
  // DenseSet<Function *> DeadFunctions;
  // DenseSet<FunctionOpInterface *> DeadFunctions;
  llvm::DenseSet<Operation *> DeadFunctions;

  bool ForceStop = false;
  // ProfileSummaryInfo &PSI;
};

/// InlineAdvice that tracks changes post inlining. For that reason, it only
/// overrides the "successful inlining" extension points.
// class LLVM_ABI MLInlineAdvice : public llvm::InlineAdvice {
class MLInlineAdvice {
public:
  // MLInlineAdvice(MLInlineAdvisor *Advisor, CallBase &CB,
  MLInlineAdvice(MLInlineAdvisor *Advisor, CallOpInterface CB, //FunctionOpInterface Caller,
                              // FunctionOpInterface Callee,
                 bool Recommendation);
                //  llvm::OptimizationRemarkEmitter &ORE, bool Recommendation);
  // ~MLInlineAdvice() override = default;
  virtual ~MLInlineAdvice() = default;

  // void recordInliningImpl() override;
  // void recordInliningWithCalleeDeletedImpl() override;
  // void recordUnsuccessfulInliningImpl(const llvm::InlineResult &Result) override;
  // void recordUnattemptedInliningImpl() override;
  virtual void recordInliningImpl();
  virtual void recordInliningWithCalleeDeletedImpl();
  virtual void recordUnsuccessfulInliningImpl(LogicalResult Result);
  virtual void recordUnattemptedInliningImpl();

  MLInlineAdvisor *const Advisor;

  FunctionOpInterface Caller;
  FunctionOpInterface Callee;

  FunctionOpInterface getCaller() const { return Caller; }
  FunctionOpInterface getCallee() const { return Callee; }

  const int64_t CallerIRSize;
  const int64_t CalleeIRSize;
  const int64_t CallerAndCalleeEdges;
  void updateCachedCallerFPI() const;

  bool isInliningRecommended() const { return IsInliningRecommended; }

protected:
  const bool IsInliningRecommended;


private:
  void reportContextForRemark(remark::detail::InFlightRemark &OR);
  MLInlineAdvisor *getAdvisor() const {
  //   // return static_cast<MLInlineAdvisor *>(Advisor);
    return Advisor;
  };
  // Make a copy of the FPI of the caller right before inlining. If inlining
  // fails, we can just update the cache with that value.
  const llvm::FunctionPropertiesInfo PreInlineCallerFPI;
  // std::optional<llvm::FunctionPropertiesUpdater> FPU;
  Location callLoc;
};

std::unique_ptr<MLInlineAdvisor>
getDevelopmentModeAdvisor(Operation *moduleOp, AnalysisManager &AM,
                        std::function<bool(const Inliner::ResolvedCall &)> getDefaultAdvice);

} // namespace mlir 













class MLIRCallAnalyzer {
public:
  explicit MLIRCallAnalyzer(const mlir::Inliner::ResolvedCall &resolvedCall)
      : resolvedCall(resolvedCall),
        candidateCall(resolvedCall.call),
        calleeRegion(resolvedCall.targetNode->getCallableRegion()) {}

  virtual ~MLIRCallAnalyzer() = default;

  llvm::SmallVector<mlir::Attribute> getOperandAttrs(mlir::Operation *op) const {
    llvm::SmallVector<mlir::Attribute> attrs;
    attrs.reserve(op->getNumOperands());
    for (mlir::Value v : op->getOperands())
      attrs.push_back(getSimplifiedAttr(v));
    return attrs;
  }

  static int computeCandidateCallsiteCost(mlir::CallOpInterface call) {
    static constexpr int kInstrCost = 5;
    static constexpr int kCallPenalty = 25;

    // Eliminating the candidate call saves the call op (5), call overhead (25),
    // and argument setup (5 per non-constant argument).
    int callsiteCost = kCallPenalty + kInstrCost;
    for (mlir::Value arg : call.getArgOperands()) {
      if (!mlir::matchPattern(arg, mlir::m_Constant()))
        callsiteCost += kInstrCost;
    }
    return callsiteCost;
  }

  

  mlir::LogicalResult analyze() {
    if (!calleeRegion || calleeRegion->empty())
      return mlir::failure();

    if (mlir::failed(onAnalysisStart()))
      return mlir::failure();

    // 1. Seed SimplifiedValues from call-site arguments -> callee entry args.
    mlir::Block &entryBlock = calleeRegion->front();
    auto callArgs = candidateCall.getArgOperands();
    if (callArgs.size() != entryBlock.getNumArguments())
      return mlir::failure();

    for (auto [argVal, blockArg] : llvm::zip(callArgs, entryBlock.getArguments())) {
      mlir::Attribute constAttr;
      if (mlir::matchPattern(argVal, mlir::m_Constant(&constAttr))) {
        simplifiedValues[blockArg] = constAttr;
        ++numConstantArgs;
      }
    }

    // 2. Worklist traversal of reachable blocks in the callee region.
    worklist.push_back(&entryBlock);
    visitedBlocks.insert(&entryBlock);

    while (!worklist.empty()) {
      mlir::Block *bb = worklist.pop_back_val();
      if (shouldStop())
        break;

      onBlockStart(bb);
      if (mlir::failed(analyzeBlock(bb)))
        return mlir::failure();
      onBlockAnalyzed(bb);
    }

    // 3. Account for blocks proven unreachable by call-site constant args.
    totalCalleeBlocks = calleeRegion->getBlocks().size();
    numDeadBlocks = totalCalleeBlocks - visitedBlocks.size();

    return finalizeAnalysis();
  }

protected:
  // Virtual hooks mirroring llvm::CallAnalyzer.
  virtual mlir::LogicalResult onAnalysisStart() { return mlir::success(); }
  virtual mlir::LogicalResult finalizeAnalysis() { return mlir::success(); }
  virtual bool shouldStop() { return false; }

  virtual void onBlockStart(mlir::Block *bb) {}
  virtual void onBlockAnalyzed(mlir::Block *bb) {}
  virtual void onOperationAnalyzed(mlir::Operation *op, bool simplified) {}
  virtual void onCallPenalty(mlir::CallOpInterface nestedCall) {}
  virtual void onCallArgumentSetup(mlir::CallOpInterface nestedCall) {}
  virtual void onLoopFound(mlir::LoopLikeOpInterface loopOp) {}

  // Helper: look up constant attribute from SimplifiedValues or defining op.
  mlir::Attribute getSimplifiedAttr(mlir::Value v) const {
    if (auto it = simplifiedValues.find(v); it != simplifiedValues.end())
      return it->second;
    mlir::Attribute attr;
    if (mlir::matchPattern(v, mlir::m_Constant(&attr)))
      return attr;
    return {};
  }

  // static bool isZeroCostOp(mlir::Operation *op) {
  //   if (op->hasTrait<mlir::OpTrait::IsTerminator>() ||
  //       op->hasTrait<mlir::OpTrait::ConstantLike>())
  //     return true;
  //   if (llvm::isa<mlir::UnrealizedConversionCastOp, mlir::CastOpInterface>(op))
  //     return true;
  //   // Pure ops with no results (e.g., debug/metadata/lifetime intrinsics).
  //   if (op->getNumResults() == 0 && mlir::isPure(op))
  //     return true;
  //   return false;
  // }

  bool isZeroCostOp(mlir::Operation *op) {
    // 1. Control-flow terminators and artifact casts.
    if (op->hasTrait<mlir::OpTrait::IsTerminator>() ||
        llvm::isa<mlir::UnrealizedConversionCastOp>(op))
      return true;

    // 2. Constants and 0-operand pure materializations (undef, poison, addressof, etc.).
    if (op->hasTrait<mlir::OpTrait::ConstantLike>() ||
        mlir::matchPattern(op, mlir::m_Constant()))
      return true;
    if (op->getNumOperands() == 0 && op->getNumRegions() == 0 &&
        mlir::isPure(op))
      return true;

    // 3. Pure zero-result metadata/debug ops.
    if (op->getNumResults() == 0 && op->getNumRegions() == 0 &&
        mlir::isPure(op))
      return true;

    // 4. Generic memory-slot allocations (alloca) and zero-result slot markers
    //    (lifetime.start/end, debug value markers) — distinct from
    //    PromotableMemOpInterface, which represents actual loads and stores.
    if (llvm::isa<mlir::PromotableAllocationOpInterface>(op))
      return true;
    if (op->getNumResults() == 0 && llvm::isa<mlir::PromotableOpInterface>(op))
      return true;

    // 5. Generic zero-cost views / sub-element offset calculations.
    if (llvm::isa<mlir::ViewLikeOpInterface,
                  mlir::DestructurableAccessorOpInterface>(op))
      return true;

    return false;
  }
  
  bool trySimplifyOp(mlir::Operation *op) {
    if (isZeroCostOp(op) || op->getNumResults() == 0 || op->getNumRegions() > 0)
      return false;
    if (!mlir::isPure(op))
      return false;
    for (mlir::Value operand : op->getOperands()) {
      if (!getSimplifiedAttr(operand))
        return false;
    }
    ++numSimplifiedOps;
    return true;
  }

  mlir::LogicalResult analyzeBlock(mlir::Block *bb) {
    for (mlir::Operation &op : *bb) {
      if (shouldStop())
        return mlir::success();

      bool simplified = trySimplifyOp(&op);


      llvm::TypeSwitch<mlir::Operation *>(&op)
      .Case<mlir::CallOpInterface>([&](mlir::CallOpInterface nestedCall) {
        onCallPenalty(nestedCall);
        onCallArgumentSetup(nestedCall);
      })
      .Case<mlir::LoopLikeOpInterface>([&](mlir::LoopLikeOpInterface loopOp) {
        onLoopFound(loopOp);
        for (mlir::Region &r : loopOp->getRegions())
          analyzeNestedRegion(r);
      })
      .Case<mlir::RegionBranchOpInterface>([&](mlir::RegionBranchOpInterface regionBranch) {
        // Handles scf.if, scf.index_switch, etc. without depending on SCF.
        llvm::SmallVector<mlir::RegionSuccessor> successors;
        regionBranch.getEntrySuccessorRegions(getOperandAttrs(&op), successors);
        if (successors.size() < op.getNumRegions()) {
          simplified = true;
          ++numSimplifiedOps;
        }
        for (const mlir::RegionSuccessor &succ : successors) {
          if (mlir::Region *targetRegion = succ.getSuccessor())
            analyzeNestedRegion(*targetRegion);
        }
      })
      .Case<mlir::BranchOpInterface>([&](mlir::BranchOpInterface branch) {
        // Handles cf.br, cf.cond_br, cf.switch, llvm.cond_br, etc.
        if (mlir::Block *uniqueSucc =
                branch.getSuccessorForOperands(getOperandAttrs(&op))) {
          if (op.getNumSuccessors() > 1) {
            simplified = true;
            ++numSimplifiedOps;
          }
          enqueueSuccessor(uniqueSucc);
        } else {
          for (mlir::Block *succ : op.getSuccessors())
            enqueueSuccessor(succ);
        }
      })
      .Default([&](mlir::Operation *genericOp) {
        if (genericOp->hasTrait<mlir::OpTrait::IsTerminator>()) {
          for (mlir::Block *succ : genericOp->getSuccessors())
            enqueueSuccessor(succ);
        }
      });

      onOperationAnalyzed(&op, simplified);
    }
    return mlir::success();
  }

  void analyzeNestedRegion(mlir::Region &region) {
    if (region.empty())
      return;
    for (mlir::Block &b : region)
      (void)analyzeBlock(&b);
  }

  void enqueueSuccessor(mlir::Block *succ) {
    if (succ && visitedBlocks.insert(succ).second)
      worklist.push_back(succ);
  }

  const mlir::Inliner::ResolvedCall &resolvedCall;
  mlir::CallOpInterface candidateCall;
  mlir::Region *calleeRegion;

  llvm::DenseMap<mlir::Value, mlir::Attribute> simplifiedValues;
  llvm::DenseSet<mlir::Block *> visitedBlocks;
  llvm::SmallVector<mlir::Block *, 16> worklist;

  size_t totalCalleeBlocks = 0;
  size_t numDeadBlocks = 0;
  size_t numSimplifiedOps = 0;
  size_t numConstantArgs = 0;
};

class MLIRInlineCostFeaturesAnalyzer final : public MLIRCallAnalyzer {
public:
  using MLIRCallAnalyzer::MLIRCallAnalyzer;

  const llvm::InlineCostFeatures &features() const { return costFeatures; }

private:
  // Default cost constants matching LLVM's InlineConstants defaults.
  static constexpr int kInstrCost = 5;
  static constexpr int kCallPenalty = 25;

  llvm::InlineCostFeatures costFeatures{};

  void increment(llvm::InlineCostFeatureIndex idx, int delta = 1) {
    costFeatures[static_cast<size_t>(idx)] += delta;
  }

  void set(llvm::InlineCostFeatureIndex idx, int value) {
    costFeatures[static_cast<size_t>(idx)] = value;
  }

  void onCallPenalty(mlir::CallOpInterface) override {
    increment(llvm::InlineCostFeatureIndex::call_penalty, kCallPenalty);
  }

  void onCallArgumentSetup(mlir::CallOpInterface nestedCall) override {
    int nonConstArgs = 0;
    for (mlir::Value arg : nestedCall.getArgOperands()) {
      if (!getSimplifiedAttr(arg))
        ++nonConstArgs;
    }
    increment(llvm::InlineCostFeatureIndex::call_argument_setup,
              nonConstArgs * kInstrCost);
  }

  void onLoopFound(mlir::LoopLikeOpInterface) override {
    increment(llvm::InlineCostFeatureIndex::num_loops, 1);
  }

  // void onOperationAnalyzed(mlir::Operation *op, bool simplified) override {
  //   if (!simplified && !op->hasTrait<mlir::OpTrait::IsTerminator>()) {
  //     increment(llvm::InlineCostFeatureIndex::unsimplified_common_instructions,
  //               kInstrCost);
  //   }
  // }
  void onOperationAnalyzed(mlir::Operation *op, bool simplified) override {
    if (!simplified && !isZeroCostOp(op) &&
        !llvm::isa<mlir::CallOpInterface>(op)) {
      // llvm::errs() << "FAIL TWO [cost +5] " << op->getName() << "\n";
      increment(llvm::InlineCostFeatureIndex::unsimplified_common_instructions,
                kInstrCost);
    }
  }

  // mlir::LogicalResult finalizeAnalysis() override {
  //   set(llvm::InlineCostFeatureIndex::dead_blocks,
  //       static_cast<int>(numDeadBlocks));
  //   set(llvm::InlineCostFeatureIndex::simplified_instructions,
  //       static_cast<int>(numSimplifiedOps));
  //   set(llvm::InlineCostFeatureIndex::constant_args,
  //       static_cast<int>(numConstantArgs));
  //   set(llvm::InlineCostFeatureIndex::is_multiple_blocks,
  //       totalCalleeBlocks > 1 ? 1 : 0);
  //   return mlir::success();
  // }
  mlir::LogicalResult finalizeAnalysis() override {
    set(llvm::InlineCostFeatureIndex::callsite_cost,
        -computeCandidateCallsiteCost(candidateCall));
    set(llvm::InlineCostFeatureIndex::dead_blocks,
        static_cast<int>(numDeadBlocks));
    set(llvm::InlineCostFeatureIndex::simplified_instructions,
        static_cast<int>(numSimplifiedOps));
    set(llvm::InlineCostFeatureIndex::constant_args,
        static_cast<int>(numConstantArgs));
    set(llvm::InlineCostFeatureIndex::is_multiple_blocks,
        totalCalleeBlocks > 1 ? 1 : 0);
    return mlir::success();
  }
};

#endif // MLIR_ANALYSIS_MLINLINEADVISOR_H
// #endif // LLVM_ANALYSIS_MLINLINEADVISOR_H
