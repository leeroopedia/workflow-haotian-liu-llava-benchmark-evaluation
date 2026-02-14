"""POPE (Polling-based Object Probing Evaluation) metric computation.

Evaluates model predictions on the POPE benchmark, which tests vision-language
models for object hallucination by asking yes/no questions about object
presence in images. Computes accuracy, precision, recall, F1, and yes-ratio
per category (random, popular, adversarial).

Usage:
    python -m src.metrics.pope_eval \
        --annotation-dir ./playground/data/eval/pope/coco \
        --question-file ./playground/data/eval/pope/llava_pope_test.jsonl \
        --result-file ./outputs/pope_answers.jsonl
"""

import argparse
import json
import logging
import os
from typing import Dict, List

logger = logging.getLogger(__name__)


def eval_pope(answers: List[Dict], label_file: str) -> Dict[str, float]:
    """Compute POPE metrics for a set of predictions against a label file.

    Normalizes model outputs to yes/no by checking for negative words,
    then computes binary classification metrics.

    Args:
        answers: List of answer dicts with 'text' field containing model output.
        label_file: Path to JSONL file with ground truth 'label' field (yes/no).

    Returns:
        Dict with keys: accuracy, precision, recall, f1, yes_ratio.
    """
    label_list = [json.loads(q)["label"] for q in open(label_file, "r")]

    for answer in answers:
        text = answer["text"]
        if text.find(".") != -1:
            text = text.split(".")[0]
        text = text.replace(",", "")
        words = text.split(" ")
        if "No" in words or "not" in words or "no" in words:
            answer["text"] = "no"
        else:
            answer["text"] = "yes"

    label_list = [0 if label == "no" else 1 for label in label_list]
    pred_list = [0 if answer["text"] == "no" else 1 for answer in answers]

    yes_ratio = pred_list.count(1) / len(pred_list)

    TP, TN, FP, FN = 0, 0, 0, 0
    for pred, label in zip(pred_list, label_list):
        if pred == 1 and label == 1:
            TP += 1
        elif pred == 1 and label == 0:
            FP += 1
        elif pred == 0 and label == 0:
            TN += 1
        elif pred == 0 and label == 1:
            FN += 1

    precision = float(TP) / float(TP + FP) if (TP + FP) > 0 else 0.0
    recall = float(TP) / float(TP + FN) if (TP + FN) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    acc = (TP + TN) / (TP + TN + FP + FN)

    metrics = {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "yes_ratio": yes_ratio,
    }

    print(f"TP\tFP\tTN\tFN")
    print(f"{TP}\t{FP}\t{TN}\t{FN}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 score: {f1:.4f}")
    print(f"Yes ratio: {yes_ratio:.4f}")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate POPE benchmark predictions.")
    parser.add_argument("--annotation-dir", type=str, required=True, help="Directory with coco_pope_*.json label files")
    parser.add_argument("--question-file", type=str, required=True, help="JSONL file with original questions")
    parser.add_argument("--result-file", type=str, required=True, help="JSONL file with model predictions")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    questions = [json.loads(line) for line in open(args.question_file)]
    questions = {question["question_id"]: question for question in questions}
    answers = [json.loads(q) for q in open(args.result_file)]

    for file in os.listdir(args.annotation_dir):
        assert file.startswith("coco_pope_"), f"Unexpected file: {file}"
        assert file.endswith(".json"), f"Unexpected file extension: {file}"
        category = file[10:-5]
        cur_answers = [x for x in answers if questions[x["question_id"]]["category"] == category]
        print(f"Category: {category}, # samples: {len(cur_answers)}")
        eval_pope(cur_answers, os.path.join(args.annotation_dir, file))
        print("=" * 40)
