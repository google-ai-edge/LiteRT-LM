# Copyright 2026 The ODML Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r"""LiteRT LM Evaluation Runner.

This script acts as a unified entry point for evaluating LiteRT models using
various evaluation frameworks (like `lm_eval`). It provides a consistent set of
command-line flags across different underlying frameworks, simplifying the
pipeline setup.

It parses the unified flags, maps them to the specific arguments required by
the chosen framework, and then delegates execution to that framework's CLI.

Usage example:
  bazel run //python/litert_lm_eval:litert_lm_eval \
      --model-path /path/to/model.litertlm \
      --tasks mmlu,gsm8k \
      --backend CPU \
      --output-path /path/to/save/results.json \
      --apply-chat-template

  # Using the escape hatch for framework-specific arguments
  bazel run //python/litert_lm_eval:litert_lm_eval \
      --model-path /path/to/model.litertlm \
      --tasks mmlu \
      --framework-args "limit=10" \
      --apply-chat-template
"""

import argparse
import json
import sys

import lm_eval
import lm_eval.tasks

from litert_lm_eval import utils
from litert_lm_eval.runners.lm_eval_runner import litert_lm_model  # pylint: disable=unused-import


def main():
  parser = argparse.ArgumentParser(description="LiteRT LM Eval Runner")

  parser.add_argument(
      "--model-path", type=str, required=True, help="Path to the model file."
  )
  parser.add_argument(
      "--tasks",
      type=str,
      required=True,
      help="Comma-separated list of tasks to run (e.g., 'mmlu,gsm8k').",
  )
  parser.add_argument(
      "--backend",
      type=str,
      default="CPU",
      help=(
          "Backend to use (e.g., 'CPU', 'GPU', or any custom backend name"
          " registered in ExecutorBackendRegistry)."
      ),
  )

  parser.add_argument(
      "--num-fewshot",
      type=int,
      default=None,
      help="Number of examples in few-shot context.",
  )
  parser.add_argument(
      "--limit",
      type=float,
      default=None,
      help="Limit examples per task (integer count or fraction).",
  )

  # Escape hatch
  parser.add_argument(
      "--framework-args",
      type=str,
      default="",
      help=(
          "Additional arguments to pass strictly to the model constructor "
          "(comma-separated key=value pairs or flags)."
      ),
  )

  parser.add_argument(
      "--output-path",
      type=str,
      default=None,
      help="Path to save the evaluation results as a JSON file.",
  )
  parser.add_argument(
      "--apply-chat-template",
      action="store_true",
      help=(
          "Enables chat template application for evaluation requests. This flag"
          " must always be set to True because the underlying LiteRT LM runner"
          " intrinsically handles conversation formatting and applies the"
          " model's chat template automatically to all internal context inputs."
      ),
  )

  args, unknown = parser.parse_known_args()

  # Assert that the chat template is always applied. Though the actual
  # application of the chat template is handled by the model runner.
  assert args.apply_chat_template, "--apply-chat-template must be True"

  # Construct the model_args string required by lm_eval.
  model_args_str = f"model_path={args.model_path},backend={args.backend}"

  if args.framework_args:
    model_args_str += f",{args.framework_args}"

  tasks = args.tasks.split(",") if args.tasks else []

  # Parse unknown args into kwargs for simple_evaluate.
  kwargs = utils.parse_unknown_args(unknown)

  print(f"Running evaluation with model 'litert_lm' on tasks: {tasks}")
  results = lm_eval.simple_evaluate(
      model="litert_lm",
      model_args=model_args_str,
      tasks=tasks,
      num_fewshot=args.num_fewshot,
      limit=args.limit,
      apply_chat_template=args.apply_chat_template,
      **kwargs,  # Pass any remaining flags.
  )

  if results is not None:
    print(json.dumps(results["results"], indent=2, default=str))
    if args.output_path:
      with open(args.output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
      print(f"\nResults successfully saved to {args.output_path}")
    print("\nEvaluation successful.")


if __name__ == "__main__":
  main()
