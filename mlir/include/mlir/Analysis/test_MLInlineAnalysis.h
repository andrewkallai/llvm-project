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

  void setMLInlineAdvice(std::unique_ptr<MLInlineAdvice> mlInlineAdvice){ advice = std::move(mlInlineAdvice); }
  MLInlineAdvice *getMLInlineAdvice(){ return advice.get(); }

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
  CallGraph &CG;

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

#endif // MLIR_ANALYSIS_MLINLINEADVISOR_H
// #endif // LLVM_ANALYSIS_MLINLINEADVISOR_H
