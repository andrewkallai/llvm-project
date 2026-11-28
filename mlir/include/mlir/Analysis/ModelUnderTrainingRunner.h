//===- ModelUnderTrainingRunner.h -- 'development' mode runner --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//

#ifndef MLIR_ANALYSIS_MODELUNDERTRAININGRUNNER_H
#define MLIR_ANALYSIS_MODELUNDERTRAININGRUNNER_H

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/iterator_range.h"
#include "llvm/Analysis/TensorSpec.h"
#include "llvm/Config/llvm-config.h"

#ifdef LLVM_HAVE_TFLITE
#include "mlir/Analysis/MLModelRunner.h"
#include "llvm/Analysis/Utils/TFUtils.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/PassManager.h"

namespace mlir {

/// ModelUnderTrainingRunner - training mode implementation. It uses TFLite
/// to dynamically load and evaluate a TF SavedModel
/// (https://www.tensorflow.org/guide/saved_model) converted to TFLite. see
/// lib/Analysis/models/saved-model-to-tflite.py. Runtime performance is
/// sacrificed for ease of use while training.
class ModelUnderTrainingRunner final : public MLModelRunner {
public:
  // Disallows copy and assign.
  ModelUnderTrainingRunner(const ModelUnderTrainingRunner &) = delete;
  ModelUnderTrainingRunner &
  operator=(const ModelUnderTrainingRunner &) = delete;

  const std::vector<llvm::TensorSpec> &extraOutputsForLoggingSpecs() const {
    return ExtraOutputsForLogging;
  }

  const void *getUntypedExtraOutputValue(size_t ExtraOutputIndex) const {
    return lastEvaluationResult()->getUntypedTensorValue(ExtraOutputIndex + 1);
  }

  const std::optional<llvm::TFModelEvaluator::EvaluationResult> &
  lastEvaluationResult() const {
    return LastEvaluationResult;
  }
  static bool classof(const MLModelRunner *R) {
    return R->getKind() == MLModelRunner::Kind::Development;
  }

  static std::unique_ptr<ModelUnderTrainingRunner>
  createAndEnsureValid(MLIRContext &Ctx, const std::string &ModelPath,
                       StringRef DecisionName,
                       const std::vector<llvm::TensorSpec> &InputSpecs,
                       StringRef OutputSpecsPathOverride = "");

  ModelUnderTrainingRunner(
      MLIRContext &Ctx, const std::string &ModelPath,
      const std::vector<llvm::TensorSpec> &InputSpecs,
      const std::vector<llvm::TensorSpec> &OutputSpecs,
      const std::vector<llvm::TensorSpec> &ExtraOutputsForLogging = {});

  bool isValid() const { return !!Evaluator; }

private:
  std::unique_ptr<llvm::TFModelEvaluator> Evaluator;
  const std::vector<llvm::TensorSpec> OutputSpecs;
  const std::vector<llvm::TensorSpec> ExtraOutputsForLogging;
  std::optional<llvm::TFModelEvaluator::EvaluationResult> LastEvaluationResult;
  void *evaluateUntyped() override;
};

} // namespace mlir 
#endif // define(LLVM_HAVE_TFLITE)
#endif // MLIR_ANALYSIS_MODELUNDERTRAININGRUNNER_H
