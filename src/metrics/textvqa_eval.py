"""TextVQA accuracy evaluation.

Computes TextVQA accuracy using the M4C answer normalization pipeline and
soft scoring against 10 human reference answers. Each prediction receives
a score based on how many human annotators provided the same answer.

Usage:
    python -m src.metrics.textvqa_eval \
        --annotation-file ./playground/data/eval/textvqa/TextVQA_0.5.1_val.json \
        --result-file ./outputs/textvqa_answers.jsonl
"""

import argparse
import json
import logging
import os
import re
from typing import Optional

from src.utils.answer_processor import TextVQAAccuracyEvaluator

logger = logging.getLogger(__name__)


def prompt_processor(prompt: str) -> str:
    """Extract the core question from a TextVQA prompt.

    TextVQA prompts may include OCR tokens as context. This function
    strips the OCR prefix and returns the normalized question.

    Args:
        prompt: Raw prompt string from the model output file.

    Returns:
        Lowercased question string.
    """
    if prompt.startswith("OCR tokens: "):
        pattern = r"Question: (.*?) Short answer:"
        match = re.search(pattern, prompt, re.DOTALL)
        question = match.group(1)
    elif "Reference OCR token: " in prompt and len(prompt.split("\n")) == 3:
        if prompt.startswith("Reference OCR token:"):
            question = prompt.split("\n")[1]
        else:
            question = prompt.split("\n")[0]
    elif len(prompt.split("\n")) == 2:
        question = prompt.split("\n")[0]
    else:
        raise ValueError(f"Unrecognized prompt format: {prompt[:100]}")

    return question.lower()


def eval_textvqa(
    annotation_file: str,
    result_file: str,
    result_dir: Optional[str] = None,
) -> None:
    """Evaluate TextVQA predictions against ground truth annotations.

    Args:
        annotation_file: Path to the TextVQA annotation JSON file.
        result_file: Path to a single JSONL result file (or None if using result_dir).
        result_dir: Path to a directory of JSONL result files to evaluate.
    """
    evaluator = TextVQAAccuracyEvaluator()

    def _eval_single(ann_file: str, res_file: str) -> None:
        experiment_name = os.path.splitext(os.path.basename(res_file))[0]
        print(experiment_name)

        annotations = json.load(open(ann_file))["data"]
        annotations = {
            (annotation["image_id"], annotation["question"].lower()): annotation
            for annotation in annotations
        }
        results = [json.loads(line) for line in open(res_file)]

        pred_list = []
        for result in results:
            annotation = annotations[
                (result["question_id"], prompt_processor(result["prompt"]))
            ]
            pred_list.append(
                {
                    "pred_answer": result["text"],
                    "gt_answers": annotation["answers"],
                }
            )

        accuracy = evaluator.eval_pred_list(pred_list)
        print(f"Samples: {len(pred_list)}\nAccuracy: {100.0 * accuracy:.2f}%\n")

    if result_file is not None:
        _eval_single(annotation_file, result_file)

    if result_dir is not None:
        for fname in sorted(os.listdir(result_dir)):
            if not fname.endswith(".jsonl"):
                logger.info("Skipping %s", fname)
                continue
            _eval_single(annotation_file, os.path.join(result_dir, fname))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate TextVQA predictions.")
    parser.add_argument("--annotation-file", type=str, required=True, help="TextVQA annotation JSON file")
    parser.add_argument("--result-file", type=str, default=None, help="Single JSONL result file")
    parser.add_argument("--result-dir", type=str, default=None, help="Directory of JSONL result files")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    eval_textvqa(args.annotation_file, args.result_file, args.result_dir)
