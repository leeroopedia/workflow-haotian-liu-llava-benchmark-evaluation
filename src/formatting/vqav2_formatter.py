"""VQAv2 result formatting for EvalAI submission.

Converts raw model answer JSONL files into the JSON format required by the
VQAv2 EvalAI evaluation server. Applies answer normalization using the
EvalAI answer processor.

Usage:
    python -m src.formatting.vqav2_formatter \
        --dir ./playground/data/eval/vqav2 \
        --ckpt llava-v1.5-13b \
        --split llava_vqav2_mscoco_test-dev2015
"""

import argparse
import json
import logging
import os
from typing import List, Dict

from src.utils.answer_processor import EvalAIAnswerProcessor

logger = logging.getLogger(__name__)


def convert_vqav2_for_submission(
    data_dir: str,
    ckpt: str,
    split: str,
) -> str:
    """Convert raw VQAv2 answers to EvalAI submission format.

    Reads the merged answer JSONL, applies answer normalization, and writes
    a JSON file ready for upload to the VQAv2 EvalAI server.

    Args:
        data_dir: Base VQAv2 data directory.
        ckpt: Checkpoint name used in the answers subdirectory.
        split: Dataset split name.

    Returns:
        Path to the generated submission file.
    """
    src = os.path.join(data_dir, "answers", split, ckpt, "merge.jsonl")
    test_split_file = os.path.join(data_dir, "llava_vqav2_mscoco_test2015.jsonl")
    dst = os.path.join(data_dir, "answers_upload", split, f"{ckpt}.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)

    results = []
    error_line = 0
    for line in open(src):
        try:
            results.append(json.loads(line))
        except json.JSONDecodeError:
            error_line += 1

    results = {x["question_id"]: x["text"] for x in results}
    test_split = [json.loads(line) for line in open(test_split_file)]
    split_ids = set([x["question_id"] for x in test_split])

    logger.info(
        "Total results: %d, total split: %d, error lines: %d",
        len(results), len(test_split), error_line,
    )

    answer_processor = EvalAIAnswerProcessor()
    all_answers: List[Dict] = []

    for x in test_split:
        if x["question_id"] not in results:
            all_answers.append({"question_id": x["question_id"], "answer": ""})
        else:
            all_answers.append(
                {
                    "question_id": x["question_id"],
                    "answer": answer_processor(results[x["question_id"]]),
                }
            )

    with open(dst, "w") as f:
        json.dump(all_answers, f)

    logger.info("Submission file written to %s", dst)
    return dst


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert VQAv2 answers for EvalAI submission.")
    parser.add_argument("--dir", type=str, default="./playground/data/eval/vqav2", help="VQAv2 data directory")
    parser.add_argument("--ckpt", type=str, required=True, help="Checkpoint name")
    parser.add_argument("--split", type=str, required=True, help="Dataset split")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    convert_vqav2_for_submission(args.dir, args.ckpt, args.split)
