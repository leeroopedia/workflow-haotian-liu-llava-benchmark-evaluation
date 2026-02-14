"""GPT-4 review score aggregation for open-ended benchmarks.

Parses JSONL files containing GPT-4 review scores (from eval_gpt_review.py)
and computes per-category and overall relative scores. Used to summarize
results from LLaVA-Bench and similar GPT-4-judged benchmarks.

Usage:
    python -m src.metrics.gpt_review \
        --dir ./playground/data/eval/llava-bench-in-the-wild/reviews \
        --version 0613
"""

import argparse
import json
import logging
import os
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


def summarize_gpt_review(
    review_dir: Optional[str] = None,
    files: Optional[List[str]] = None,
    version: Optional[str] = None,
    select: Optional[List[str]] = None,
    ignore: Optional[List[int]] = None,
) -> Dict[str, Dict[str, float]]:
    """Aggregate GPT-4 review scores from JSONL files.

    Each review JSONL file contains lines with:
        {"question_id": int, "category": str, "tuple": [score1, score2]}
    where score1 is the reference score and score2 is the model score.

    Args:
        review_dir: Directory containing review JSONL files.
        files: Specific file paths to process (overrides review_dir listing).
        version: GPT version filter ('0613' or '0314').
        select: Config name substrings to filter for.
        ignore: Question IDs to exclude from aggregation.

    Returns:
        Dict mapping category names to dicts with 'relative_score',
        'ref_score', and 'model_score' keys.
    """
    if ignore is None:
        ignore = []

    if files and len(files) > 0:
        review_files = files
    elif review_dir:
        review_files = [
            x
            for x in os.listdir(review_dir)
            if x.endswith(".jsonl")
            and (
                x.startswith("gpt4_text")
                or x.startswith("reviews_")
                or x.startswith("review_")
                or "review" in review_dir
            )
        ]
    else:
        raise ValueError("Either review_dir or files must be provided")

    all_results = {}

    for review_file in sorted(review_files):
        config = os.path.basename(review_file).replace("gpt4_text_", "").replace(".jsonl", "")

        if select is not None and any(x not in config for x in select):
            continue

        if "0613" in config:
            file_version = "0613"
        else:
            file_version = "0314"
        if version is not None and version != file_version:
            continue

        scores = defaultdict(list)
        print(config)

        file_path = os.path.join(review_dir, review_file) if review_dir is not None else review_file
        with open(file_path) as f:
            for review_str in f:
                review = json.loads(review_str)
                if review["question_id"] in ignore:
                    continue
                if "category" in review:
                    scores[review["category"]].append(review["tuple"])
                    scores["all"].append(review["tuple"])
                else:
                    if "tuple" in review:
                        scores["all"].append(review["tuple"])
                    else:
                        scores["all"].append(review["score"])

        config_results = {}
        for k, v in sorted(scores.items()):
            stats = np.asarray(v).mean(0).tolist()
            stats = [round(x, 3) for x in stats]
            relative_score = round(stats[1] / stats[0] * 100, 1)
            ref_score = round(stats[0] * 10, 1)
            model_score = round(stats[1] * 10, 1)
            print(k, relative_score, ref_score, model_score)
            config_results[k] = {
                "relative_score": relative_score,
                "ref_score": ref_score,
                "model_score": model_score,
            }

        print("=" * 40)
        all_results[config] = config_results

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize GPT-4 review scores.")
    parser.add_argument("-d", "--dir", default=None, help="Directory with review JSONL files")
    parser.add_argument("-v", "--version", default=None, help="GPT version filter (0613 or 0314)")
    parser.add_argument("-s", "--select", nargs="*", default=None, help="Config name substrings to filter")
    parser.add_argument("-f", "--files", nargs="*", default=[], help="Specific review files to process")
    parser.add_argument("-i", "--ignore", nargs="*", default=[], help="Question IDs to exclude")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    ignore_ids = [int(x) for x in args.ignore] if args.ignore else []
    summarize_gpt_review(
        review_dir=args.dir,
        files=args.files,
        version=args.version,
        select=args.select,
        ignore=ignore_ids,
    )
