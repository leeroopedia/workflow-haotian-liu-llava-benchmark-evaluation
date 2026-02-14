"""ScienceQA evaluation with per-category accuracy breakdown.

Evaluates model predictions on the ScienceQA benchmark, parsing multi-choice
answers from free-text model outputs and computing accuracy with separate
tracking of image-based (multimodal) questions.

Usage:
    python -m src.metrics.scienceqa_eval \
        --base-dir ./playground/data/eval/scienceqa \
        --result-file ./outputs/scienceqa_answers.jsonl \
        --output-file ./outputs/scienceqa_output.json \
        --output-result ./outputs/scienceqa_result.json
"""

import argparse
import json
import logging
import os
import re
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

OPTIONS = ["A", "B", "C", "D", "E"]


def get_pred_idx(prediction: str, choices: List[str], options: List[str] = OPTIONS) -> int:
    """Map a predicted option letter to its index.

    Args:
        prediction: Predicted option letter (e.g., 'C').
        choices: List of answer choices for this question.
        options: List of option letters.

    Returns:
        Index of the predicted option, or -1 if parsing failed.
    """
    if prediction in options[: len(choices)]:
        return options.index(prediction)
    return -1


def eval_scienceqa(
    base_dir: str,
    result_file: str,
    output_file: str,
    output_result: str,
    split: str = "test",
    options: List[str] = OPTIONS,
) -> Dict:
    """Evaluate ScienceQA predictions.

    Args:
        base_dir: Base directory containing pid_splits.json and problems.json.
        result_file: Path to JSONL file with model predictions.
        output_file: Path to write detailed per-question analysis JSON.
        output_result: Path to write summary results JSON.
        split: Dataset split to evaluate ('test', 'val', etc.).
        options: List of option letters.

    Returns:
        Dict with accuracy, correct count, total count, and per-question results.
    """
    split_indices = json.load(open(os.path.join(base_dir, "pid_splits.json")))[split]
    problems = json.load(open(os.path.join(base_dir, "problems.json")))
    predictions = [json.loads(line) for line in open(result_file)]
    predictions = {pred["question_id"]: pred for pred in predictions}
    split_problems = {idx: problems[idx] for idx in split_indices}

    results = {"correct": [], "incorrect": []}
    sqa_results = {
        "acc": None,
        "correct": None,
        "count": None,
        "results": {},
        "outputs": {},
    }

    for prob_id, prob in split_problems.items():
        if prob_id not in predictions:
            pred = {"text": "FAILED", "prompt": "Unknown"}
            pred_text = "FAILED"
        else:
            pred = predictions[prob_id]
            pred_text = pred["text"]

        # Parse the predicted answer from free-text output
        if pred_text in options:
            answer = pred_text
        elif len(pred_text) >= 3 and pred_text[0] in options and pred_text[1:3] == ". ":
            answer = pred_text[0]
        else:
            pattern = re.compile(r"The answer is ([A-Z]).")
            res = pattern.findall(pred_text)
            if len(res) == 1:
                answer = res[0]
            else:
                answer = "FAILED"

        pred_idx = get_pred_idx(answer, prob["choices"], options)

        analysis = {
            "question_id": prob_id,
            "parsed_ans": answer,
            "ground_truth": options[prob["answer"]],
            "question": pred["prompt"],
            "pred": pred_text,
            "is_multimodal": "<image>" in pred["prompt"],
        }

        sqa_results["results"][prob_id] = get_pred_idx(answer, prob["choices"], options)
        sqa_results["outputs"][prob_id] = pred_text

        if pred_idx == prob["answer"]:
            results["correct"].append(analysis)
        else:
            results["incorrect"].append(analysis)

    correct = len(results["correct"])
    total = len(results["correct"]) + len(results["incorrect"])

    multimodal_correct = len([x for x in results["correct"] if x["is_multimodal"]])
    multimodal_incorrect = len([x for x in results["incorrect"] if x["is_multimodal"]])
    multimodal_total = multimodal_correct + multimodal_incorrect

    print(
        f"Total: {total}, Correct: {correct}, "
        f"Accuracy: {correct / total * 100:.2f}%, "
        f"IMG-Accuracy: {multimodal_correct / multimodal_total * 100:.2f}%"
    )

    sqa_results["acc"] = correct / total * 100
    sqa_results["correct"] = correct
    sqa_results["count"] = total

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    with open(output_result, "w") as f:
        json.dump(sqa_results, f, indent=2)

    return sqa_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate ScienceQA predictions.")
    parser.add_argument("--base-dir", type=str, required=True, help="ScienceQA data directory")
    parser.add_argument("--result-file", type=str, required=True, help="JSONL file with model predictions")
    parser.add_argument("--output-file", type=str, required=True, help="Output JSON for per-question analysis")
    parser.add_argument("--output-result", type=str, required=True, help="Output JSON for summary results")
    parser.add_argument("--split", type=str, default="test", help="Dataset split to evaluate")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    eval_scienceqa(args.base_dir, args.result_file, args.output_file, args.output_result, args.split)
