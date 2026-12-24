//===- InlinerPass.cpp - Pass to inline function calls --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a basic inlining algorithm that operates bottom up over
// the Strongly Connect Components(SCCs) of the CallGraph. This enables a more
// incremental propagation of inlining decisions from the leafs to the roots of
// the callgraph.
//
//===----------------------------------------------------------------------===//

#include "mlir/Transforms/Passes.h"

#include "mlir/Analysis/CallGraph.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Inliner.h"
#include "llvm/Support/DebugLog.h"
#include "mlir/Analysis/test_MLInlineAnalysis.h"

namespace mlir {
#define GEN_PASS_DEF_INLINERPASS
#include "mlir/Transforms/Passes.h.inc"
} // namespace mlir

#define DEBUG_TYPE "inliner-pass"

using namespace mlir;

/// This function implements the inliner optimization pipeline.
static void defaultInlinerOptPipeline(OpPassManager &pm) {
  pm.addPass(createCanonicalizerPass());
}

//===----------------------------------------------------------------------===//
// InlinerPass
//===----------------------------------------------------------------------===//

namespace {
class InlinerPass : public impl::InlinerPassBase<InlinerPass> {
public:
  using impl::InlinerPassBase<InlinerPass>::InlinerPassBase;
  InlinerPass();
  InlinerPass(const InlinerPass &) = default;
  InlinerPass(std::function<void(OpPassManager &)> defaultPipeline);
  InlinerPass(std::function<void(OpPassManager &)> defaultPipeline,
              llvm::StringMap<OpPassManager> opPipelines);
  void runOnOperation() override;

  /// A callback provided to the inliner driver to execute
  /// the specified pass pipeline on the given operation
  /// within the context of the current inliner pass,
  /// which is passed as the first argument.
  /// runPipeline API is protected within the Pass class,
  /// so this helper is required to call it from the foreign
  /// inliner driver.
  static LogicalResult runPipelineHelper(Pass &pass, OpPassManager &pipeline,
                                         Operation *op) {
    return mlir::cast<InlinerPass>(pass).runPipeline(pipeline, op);
  }

private:
  /// Attempt to initialize the options of this pass from the given string.
  /// Derived classes may override this method to hook into the point at which
  /// options are initialized, but should generally always invoke this base
  /// class variant.
  LogicalResult initializeOptions(
      StringRef options,
      function_ref<LogicalResult(const Twine &)> errorHandler) override;

  /// Inliner configuration parameters created from the pass options.
  InlinerConfig config;
};
} // namespace

InlinerPass::InlinerPass() : InlinerPass(defaultInlinerOptPipeline) {}

InlinerPass::InlinerPass(
    std::function<void(OpPassManager &)> defaultPipelineArg)
    : InlinerPass(std::move(defaultPipelineArg),
                  llvm::StringMap<OpPassManager>{}) {}

InlinerPass::InlinerPass(std::function<void(OpPassManager &)> defaultPipeline,
                         llvm::StringMap<OpPassManager> opPipelines)
    : config(std::move(defaultPipeline), maxInliningIterations) {
  if (opPipelines.empty())
    return;

  // Update the option for the op specific optimization pipelines.
  for (auto &it : opPipelines)
    opPipelineList.addValue(it.second);
  config.setOpPipelines(std::move(opPipelines));
}

// Return true if the inlining ratio does not exceed the threshold.
static bool isProfitableToInline(const Inliner::ResolvedCall &resolvedCall,
                                 unsigned inliningThreshold) {
  // Return early, ratio <= 0U will always be false.
  if (inliningThreshold == 0U)
    return false;
  // Return early, ratio <= -1U will always be true.
  if (inliningThreshold == -1U)
    return true;

  Region *callerRegion = resolvedCall.sourceNode->getCallableRegion();
  Region *calleeRegion = resolvedCall.targetNode->getCallableRegion();

  assert(calleeRegion && callerRegion && "unexpected external node");

  auto countOps = [](Region *region) {
    unsigned count = 0;
    region->walk([&](Operation *) { ++count; });
    return count;
  };

  unsigned callerOps = countOps(callerRegion);

  // Always inline empty callees (if it is possible at all).
  if (callerOps == 0)
    return true;

  unsigned ratio = countOps(calleeRegion) * 100 / callerOps;
  LDBG() << "Callee / caller operation ratio (max: " << inliningThreshold
         << "%): " << ratio << "%";

  return ratio <= inliningThreshold;

}

// static bool isProfitableToInline(const Inliner::ResolvedCall &resolvedCall,
//                                  unsigned inliningThreshold,
//                                 std::function<std::unique_ptr<MLInlineAdvisor>(bool)> advisorFunction,
//                                  bool printInlineAdvisor) {
//   // bool defaultAdvice = false;

//   auto advisor = advisorFunction(false);
//   if (!advisor)
//     llvm_unreachable("Failed to create MLInlineAdvisor");

//   advisor->getAdvice(resolvedCall, false)->isInliningRecommended();

//   // Return early, ratio <= 0U will always be false.
//   if (inliningThreshold == 0U){
//     // advisorFunction(false)->getAdvice(resolvedCall, false)->isInliningRecommended();
//     return false;
//   }
//   // Return early, ratio <= -1U will always be true.
//   if (inliningThreshold == -1U)
//     return true;

//   Region *callerRegion = resolvedCall.sourceNode->getCallableRegion();
//   Region *calleeRegion = resolvedCall.targetNode->getCallableRegion();

//   assert(calleeRegion && callerRegion && "unexpected external node");

//   auto countOps = [](Region *region) {
//     unsigned count = 0;
//     region->walk([&](Operation *) { ++count; });
//     return count;
//   };

//   unsigned callerOps = countOps(callerRegion);

//   // Always inline empty callees (if it is possible at all).
//   if (callerOps == 0)
//     return true;

//   unsigned ratio = countOps(calleeRegion) * 100 / callerOps;
//   LDBG() << "Callee / caller operation ratio (max: " << inliningThreshold
//          << "%): " << ratio << "%";

//   if (printInlineAdvisor) {
//     LDBG_OS([&](llvm::raw_ostream &OS) {
//       advisor->print(OS);
//     });
//   }



//   return ratio <= inliningThreshold;

// }

// static bool isProfitableToInline(const Inliner::ResolvedCall &resolvedCall,
                                //  unsigned inliningThreshold,
                                // std::function<std::unique_ptr<MLInlineAdvisor>(bool)> advisorFunction,
                                //  bool printInlineAdvisor) {
// static bool isInliningRecommended(const Inliner::ResolvedCall &resolvedCall,
static bool isProfitableToInline(const Inliner::ResolvedCall &resolvedCall,
                                                    AnalysisManager am, bool mandatoryInliningFirst){
                                                    // MLInlineAdvisor *advisor, AnalysisManager am, bool mandatoryInliningFirst){
                                // std::unique_ptr<MLInlineAdvisor> advisor){

  // auto advisor = advisorFunction(isProfitableToInline(resolvedCall, inliningThreshold));
  if (auto analysis =
      am.getCachedAnalysis<MLInlineAnalysis>()) {
    if(auto advisor = analysis->get().getMLInlineAdvisor()){
    if(auto advice = advisor->getAdvice(resolvedCall, mandatoryInliningFirst)){
      bool recommendation = advice->isInliningRecommended();
      analysis->get().setMLInlineAdvice(std::move(advice));
      return recommendation;
    }
  }
  }
  return false;

  // if (!advisor)
    // llvm_unreachable("Failed to create MLInlineAdvisor");


  // if (printInlineAdvisor) {
  //   LDBG_OS([&](llvm::raw_ostream &OS) {
  //     advisor->print(OS);
  //   });
      // advisor->print(llvm::errs());
  // }
}

void InlinerPass::runOnOperation() {
  CallGraph &cg = getAnalysis<CallGraph>();

  // The inliner should only be run on operations that define a symbol table,
  // as the callgraph will need to resolve references.
  Operation *op = getOperation();

  AnalysisOptions opts;
  opts.inliner_interactive_channel_base =
      inlinerInteractiveChannelBase;
  opts.inliner_interactive_include_default =
      inlinerInteractiveIncludeDefault;
  opts.ml_advisor_keep_fpi_cache = mlAdvisorKeepFpiCache;
  opts.ml_advisor_size_increase_threshold =
      mlAdvisorSizeIncreaseThreshold;
  opts.ml_inliner_model_selector = mlInlinerModelSelector;
  opts.ml_inliner_skip_policy = mlInlinerSkipPolicy;
  opts.ml_inliner_stop_immediately = mlInlinerStopImmediately;
  opts.training_log = trainingLogPath;
  opts.ml_inliner_model_under_training = modelUnderTrainingPath;
  opts.ml_inliner_output_spec_override = outputSpecOverridePath;
  opts.ml_inliner_trained_model_feed_prefix = trainedModelFeedPrefix;
  opts.interactive_model_runner_echo_reply = interactiveModelRunnerEchoReply;

//   LDBG() << "Interactive channel: " << inlinerInteractiveChannelBase;
// LDBG() << "Include default: " << inlinerInteractiveIncludeDefault;
// LDBG() << "Keep FPI cache: " << mlAdvisorKeepFpiCache;
// LDBG() << "Size threshold: " << mlAdvisorSizeIncreaseThreshold;
// LDBG() << "Model selector: " << mlInlinerModelSelector;
// LDBG() << "Skip policy: " << static_cast<int>(mlInlinerSkipPolicy);
// LDBG() << "Stop immediately: " << mlInlinerStopImmediately;

  bool mandatoryOnly = mandatoryInliningFirst.getValue();

  if (!op->hasTrait<OpTrait::SymbolTable>()) {
    op->emitOpError() << " was scheduled to run under the inliner, but does "
                         "not define a symbol table";
    return signalPassFailure();
  }

  // By default, assume that any inlining is profitable.
  std::function<bool(const Inliner::ResolvedCall &)> profitabilityCb = [this](const Inliner::ResolvedCall &call) {
    return isProfitableToInline(call, inliningThreshold);
  };

  // std::function<bool(const Inliner::ResolvedCall &)> isInliningRecommendedCb = [this, &advisor](const Inliner::ResolvedCall &call) {
  //   return isInliningRecommended(call, advisor.get());
  // };

  llvm::InliningAdvisorMode Mode = inliningAdvisorMode.getValue();
  switch (Mode) {
  case llvm::InliningAdvisorMode::Default:
  // case llvm::InliningAdvisorMode::Release:
    LDBG() << "Using default inliner heuristic.";
    break;
  case llvm::InliningAdvisorMode::Development:
#ifdef LLVM_HAVE_TFLITE
    LDBG() << "Using development-mode inliner policy.";
    // Advisor = llvm::getDevelopmentModeAdvisor(M, MAM, GetDefaultAdvice);
#endif
    {
      MLInlineAnalysis &analysis = getAnalysis<MLInlineAnalysis>();
      // auto advisorFunction = analysis.getDevelopmentModeAdvisorFunction(mlirMlgoModel.getValue());
      // profitabilityCb = [this, advisorFunction](const Inliner::ResolvedCall &call) {
        // return isProfitableToInline(call, inliningThreshold, advisorFunction, printInlineAdvisor.getValue());
      // };
      // advisor= analysis.getDevelopmentModeAdvisorFunction(mlirMlgoModel.getValue(), profitabilityCb);
      analysis.getDevelopmentModeAdvisorFunction(mlirMlgoModel.getValue(), profitabilityCb, printInlineAdvisor, opts);
      // advisor = analysis.getMLInlineAdvisor();
      profitabilityCb = [this, &mandatoryOnly](const Inliner::ResolvedCall &call) {
        return isProfitableToInline(call, getAnalysisManager(), mandatoryOnly);
      };
      // isInliningRecommendedCb = [this, &advisorFunction](const Inliner::ResolvedCall &call) {
      //   return isInliningRecommended(call, advisorFunction.get());
      // };
    }
    break;
  case llvm::InliningAdvisorMode::Release:
  // case llvm::InliningAdvisorMode::Default:
    LDBG() << "Using release-mode inliner policy.";
    // Advisor = llvm::getReleaseModeAdvisor(M, MAM, GetDefaultAdvice);
    {
      MLInlineAnalysis &analysis = getAnalysis<MLInlineAnalysis>();
      // auto advisorFunction = analysis.getReleaseModeAdvisorFunction(mlirMlgoModel.getValue());
      // profitabilityCb = [this, advisorFunction](const Inliner::ResolvedCall &call) {
        // return isProfitableToInline(call, inliningThreshold, advisorFunction, printInlineAdvisor.getValue());
      // };
      // advisor = analysis.getDevelopmentModeAdvisorFunction(mlirMlgoModel.getValue(), profitabilityCb);
      analysis.getReleaseModeAdvisorFunction(mlirMlgoModel.getValue(), profitabilityCb, printInlineAdvisor, opts);
      // advisor = analysis.getMLInlineAdvisor();
      profitabilityCb = [this, &mandatoryOnly](const Inliner::ResolvedCall &call) {
        return isProfitableToInline(call, getAnalysisManager(), mandatoryOnly);
      };
      // isInliningRecommendedCb = [this, &advisorFunction](const Inliner::ResolvedCall &call) {
        // return isInliningRecommended(call, advisorFunction.get());
      // };
    }
    break;
  } 


  // Get an instance of the inliner.
  Inliner inliner(op, cg, *this, getAnalysisManager(), runPipelineHelper,
                  config, profitabilityCb);

  // Run the inlining.
  if (failed(inliner.doInlining()))
    signalPassFailure();

  if (mandatoryOnly){
    mandatoryOnly = false;
    // The first run erased the callables that became dead, but their nodes are
    // still in the call graph. Use a new one for the second run.
    CallGraph updatedCG(op);
    if (auto analysis = getCachedAnalysis<MLInlineAnalysis>())
      if (auto *advisor = analysis->get().getMLInlineAdvisor())
        advisor->updateCallGraph(updatedCG);
    Inliner secondInliner(op, updatedCG, *this, getAnalysisManager(),
                          runPipelineHelper, config, profitabilityCb);
    if (failed(secondInliner.doInlining()))
      signalPassFailure();
  }

  // if (advisor && printInlineAdvisor) {
  //     advisor->print(llvm::errs());
  // }
}

LogicalResult InlinerPass::initializeOptions(
    StringRef options,
    function_ref<LogicalResult(const Twine &)> errorHandler) {
  if (failed(Pass::initializeOptions(options, errorHandler)))
    return failure();

  // Initialize the pipeline builder for operations without the dedicated
  // optimization pipeline in opPipelineList to use the option string.
  // TODO: Use a generic pass manager for the pre-inline pipeline, and remove
  // this.
  if (!defaultPipelineStr.empty()) {
    std::string defaultPipelineCopy = defaultPipelineStr;
    config.setDefaultPipeline([=](OpPassManager &pm) {
      (void)parsePassPipeline(defaultPipelineCopy, pm);
    });
  } else if (defaultPipelineStr.getNumOccurrences()) {
    config.setDefaultPipeline(nullptr);
  }

  // Initialize the op specific pass pipelines.
  llvm::StringMap<OpPassManager> pipelines;
  for (OpPassManager pipeline : opPipelineList)
    if (!pipeline.empty())
      pipelines.try_emplace(pipeline.getOpAnchorName(), pipeline);
  config.setOpPipelines(std::move(pipelines));

  config.setMaxInliningIterations(maxInliningIterations);

  return success();
}

std::unique_ptr<Pass>
mlir::createInlinerPass(llvm::StringMap<OpPassManager> opPipelines) {
  return std::make_unique<InlinerPass>(defaultInlinerOptPipeline,
                                       std::move(opPipelines));
}
std::unique_ptr<Pass> mlir::createInlinerPass(
    llvm::StringMap<OpPassManager> opPipelines,
    std::function<void(OpPassManager &)> defaultPipelineBuilder) {
  return std::make_unique<InlinerPass>(std::move(defaultPipelineBuilder),
                                       std::move(opPipelines));
}
