"""MMBench result formatting for leaderboard submission.

Converts raw model answer JSONL files into the Excel format required by the
MMBench online evaluation server. Maps model predictions back to the original
annotation structure.

Usage:
    python -m src.formatting.mmbench_formatter \
        --annotation-file ./playground/data/eval/mmbench/mmbench_dev_20230712.tsv \
        --result-dir ./outputs \
        --upload-dir ./uploads \
        --experiment llava-v1.5-13b
"""

import argparse
import json
import logging
import os

import pandas as pd

logger = logging.getLogger(__name__)


def convert_mmbench_for_submission(
    annotation_file: str,
    result_dir: str,
    upload_dir: str,
    experiment: str,
) -> str:
    """Convert MMBench predictions to Excel submission format.

    Args:
        annotation_file: Path to the original MMBench TSV annotation file.
        result_dir: Directory containing the experiment's JSONL result file.
        upload_dir: Output directory for the Excel submission file.
        experiment: Experiment name (used for file naming).

    Returns:
        Path to the generated Excel file.
    """
    df = pd.read_table(annotation_file)
    cur_df = df.copy()
    cur_df = cur_df.drop(columns=["hint", "category", "source", "image", "comment", "l2-category"])
    cur_df.insert(6, "prediction", None)

    result_path = os.path.join(result_dir, f"{experiment}.jsonl")
    for pred_line in open(result_path):
        pred = json.loads(pred_line)
        cur_df.loc[df["index"] == pred["question_id"], "prediction"] = pred["text"]

    os.makedirs(upload_dir, exist_ok=True)
    output_path = os.path.join(upload_dir, f"{experiment}.xlsx")
    cur_df.to_excel(output_path, index=False, engine="openpyxl")

    logger.info("MMBench submission file written to %s", output_path)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert MMBench answers for leaderboard submission.")
    parser.add_argument("--annotation-file", type=str, required=True, help="MMBench TSV annotation file")
    parser.add_argument("--result-dir", type=str, required=True, help="Directory with JSONL result files")
    parser.add_argument("--upload-dir", type=str, required=True, help="Output directory for Excel files")
    parser.add_argument("--experiment", type=str, required=True, help="Experiment name")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    convert_mmbench_for_submission(args.annotation_file, args.result_dir, args.upload_dir, args.experiment)
