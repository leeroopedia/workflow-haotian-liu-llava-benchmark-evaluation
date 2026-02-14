"""GQA result formatting for official evaluation.

Converts raw model answer JSONL files into the JSON format required by the
GQA evaluation scripts. Normalizes answers to lowercase with trailing
periods removed.

Usage:
    python -m src.formatting.gqa_formatter \
        --src ./outputs/gqa_answers.jsonl \
        --dst ./outputs/gqa_testdev_balanced_predictions.json
"""

import argparse
import json
import logging
import os
from typing import List, Dict

logger = logging.getLogger(__name__)


def convert_gqa_for_eval(src: str, dst: str) -> str:
    """Convert GQA predictions to official evaluation format.

    Args:
        src: Path to the JSONL file with model predictions.
        dst: Path to write the formatted JSON output.

    Returns:
        Path to the generated output file.
    """
    all_answers: List[Dict] = []
    for line in open(src):
        res = json.loads(line)
        question_id = res["question_id"]
        text = res["text"].rstrip(".").lower()
        all_answers.append({"questionId": question_id, "prediction": text})

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "w") as f:
        json.dump(all_answers, f)

    logger.info("GQA predictions formatted: %d answers written to %s", len(all_answers), dst)
    return dst


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert GQA answers for official evaluation.")
    parser.add_argument("--src", type=str, required=True, help="Input JSONL file with model predictions")
    parser.add_argument("--dst", type=str, required=True, help="Output JSON file for GQA evaluation")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    convert_gqa_for_eval(args.src, args.dst)
