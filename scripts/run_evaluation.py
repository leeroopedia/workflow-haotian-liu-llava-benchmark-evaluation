#!/usr/bin/env python3
"""Run the full evaluation pipeline for a LLaVA model across benchmarks.

This script orchestrates the complete benchmark evaluation workflow:
1. Runs multi-GPU inference on selected benchmarks
2. Formats results for submission where needed
3. Computes metrics for locally-evaluated benchmarks
4. Prints a summary of all results

Usage:
    # Evaluate on all locally-scoreable benchmarks:
    python scripts/run_evaluation.py \
        --model-path liuhaotian/llava-v1.5-13b \
        --data-dir ./playground/data/eval \
        --benchmarks textvqa pope scienceqa

    # Show help:
    python scripts/run_evaluation.py --help
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

SUPPORTED_BENCHMARKS = [
    "vqav2", "gqa", "textvqa", "pope", "scienceqa",
    "mme", "mmbench", "seed", "vizwiz", "llavabench",
]

LOCALLY_SCORED = {"textvqa", "pope", "scienceqa", "gqa"}


def run_inference(
    model_path: str,
    benchmark: str,
    data_dir: str,
    conv_mode: str = "vicuna_v1",
    temperature: float = 0,
    max_tokens: int = 128,
) -> None:
    """Run inference for a single benchmark using the shell script."""
    script_path = Path(__file__).parent / "run_benchmark.sh"
    cmd = [
        "bash", str(script_path),
        "--model-path", model_path,
        "--benchmark", benchmark,
        "--data-dir", data_dir,
        "--conv-mode", conv_mode,
        "--temperature", str(temperature),
        "--max-tokens", str(max_tokens),
    ]
    logger.info("Running inference for %s...", benchmark)
    result = subprocess.run(cmd, check=True)


def run_metrics(
    benchmark: str,
    data_dir: str,
    model_name: str,
) -> Optional[Dict]:
    """Compute metrics for a locally-evaluated benchmark.

    Args:
        benchmark: Benchmark name.
        data_dir: Base evaluation data directory.
        model_name: Model checkpoint name (used for finding answer files).

    Returns:
        Dict of metrics if applicable, None otherwise.
    """
    if benchmark == "textvqa":
        from src.metrics.textvqa_eval import eval_textvqa
        eval_textvqa(
            annotation_file=os.path.join(data_dir, "textvqa", "TextVQA_0.5.1_val.json"),
            result_file=os.path.join(data_dir, "textvqa", "answers", f"{model_name}.jsonl"),
        )

    elif benchmark == "pope":
        from src.metrics.pope_eval import eval_pope
        questions = [json.loads(line) for line in open(os.path.join(data_dir, "pope", "llava_pope_test.jsonl"))]
        questions = {q["question_id"]: q for q in questions}
        answers = [json.loads(q) for q in open(os.path.join(data_dir, "pope", "answers", f"{model_name}.jsonl"))]

        annotation_dir = os.path.join(data_dir, "pope", "coco")
        for file in os.listdir(annotation_dir):
            if file.startswith("coco_pope_") and file.endswith(".json"):
                category = file[10:-5]
                cur_answers = [x for x in answers if questions[x["question_id"]]["category"] == category]
                print(f"\nCategory: {category}, # samples: {len(cur_answers)}")
                eval_pope(cur_answers, os.path.join(annotation_dir, file))

    elif benchmark == "scienceqa":
        from src.metrics.scienceqa_eval import eval_scienceqa
        answers_dir = os.path.join(data_dir, "scienceqa", "answers")
        eval_scienceqa(
            base_dir=os.path.join(data_dir, "scienceqa"),
            result_file=os.path.join(answers_dir, f"{model_name}.jsonl"),
            output_file=os.path.join(answers_dir, f"{model_name}_output.json"),
            output_result=os.path.join(answers_dir, f"{model_name}_result.json"),
        )

    elif benchmark == "gqa":
        from src.formatting.gqa_formatter import convert_gqa_for_eval
        src = os.path.join(data_dir, "gqa", "answers", model_name, "merge.jsonl")
        dst = os.path.join(data_dir, "gqa", "answers", model_name, "testdev_balanced_predictions.json")
        convert_gqa_for_eval(src, dst)
        logger.info("GQA predictions formatted. Run official GQA eval scripts on %s", dst)

    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-path", type=str, required=True,
        help="HuggingFace model path or local checkpoint directory",
    )
    parser.add_argument(
        "--data-dir", type=str, default="./playground/data/eval",
        help="Base directory containing benchmark evaluation data",
    )
    parser.add_argument(
        "--benchmarks", nargs="+", default=["textvqa", "pope", "scienceqa"],
        choices=SUPPORTED_BENCHMARKS,
        help="Benchmarks to evaluate (default: textvqa pope scienceqa)",
    )
    parser.add_argument("--conv-mode", type=str, default="vicuna_v1", help="Conversation template")
    parser.add_argument("--temperature", type=float, default=0, help="Sampling temperature (0 = greedy)")
    parser.add_argument("--max-tokens", type=int, default=128, help="Max new tokens to generate")
    parser.add_argument("--skip-inference", action="store_true", help="Skip inference, only compute metrics")
    args = parser.parse_args()

    model_name = os.path.basename(args.model_path)
    logger.info("Starting evaluation pipeline for %s", model_name)
    logger.info("Benchmarks: %s", ", ".join(args.benchmarks))

    # Step 1: Run inference
    if not args.skip_inference:
        for benchmark in args.benchmarks:
            run_inference(
                model_path=args.model_path,
                benchmark=benchmark,
                data_dir=args.data_dir,
                conv_mode=args.conv_mode,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            )

    # Step 2: Compute metrics
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    for benchmark in args.benchmarks:
        if benchmark in LOCALLY_SCORED:
            print(f"\n--- {benchmark.upper()} ---")
            run_metrics(benchmark, args.data_dir, model_name)

    print("\n" + "=" * 60)
    print("Note: VQAv2, MMBench, and VizWiz require submission to external servers.")
    print("Use the formatting scripts to prepare submission files.")
    print("=" * 60)


if __name__ == "__main__":
    main()
