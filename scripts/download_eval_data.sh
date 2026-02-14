#!/bin/bash
# Download and set up evaluation data for LLaVA benchmark evaluation.
#
# This script creates the expected directory structure and provides
# instructions for downloading each benchmark's data.
#
# Usage:
#   bash scripts/download_eval_data.sh [--data-dir ./playground/data/eval]

set -e

DATA_DIR="${1:-./playground/data/eval}"

echo "=== LLaVA Evaluation Data Setup ==="
echo "Target directory: $DATA_DIR"
echo ""

mkdir -p "$DATA_DIR"

cat << 'EOF'
STEP 1: Download the LLaVA eval.zip package
============================================
This package contains standardized question files and directory structure.

  Download from the LLaVA project and extract:
    cd playground/data/eval
    unzip eval.zip

STEP 2: Download benchmark-specific image datasets
===================================================

VQAv2:
  - Download test2015 images from https://visualqa.org/download.html
  - Place in: ${DATA_DIR}/vqav2/test2015/

GQA:
  - Download images from https://cs.stanford.edu/people/dorarad/gqa/download.html
  - Place in: ${DATA_DIR}/gqa/images/

TextVQA:
  - Download train images from https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip
  - Place in: ${DATA_DIR}/textvqa/train_images/

POPE:
  - Download COCO val2014 from https://cocodataset.org/#download
  - Place in: ${DATA_DIR}/pope/val2014/

ScienceQA:
  - Download from https://github.com/lupantech/ScienceQA
  - Place images in: ${DATA_DIR}/scienceqa/images/test/

MME:
  - Download from https://github.com/BradyFU/Awesome-Multimodal-Large-Language-Models/tree/Evaluation
  - Place in: ${DATA_DIR}/MME/MME_Benchmark_release_version/

MMBench:
  - Download from https://mmbench.opencompass.org.cn/home
  - Place TSV in: ${DATA_DIR}/mmbench/

SEED-Bench:
  - Download from https://github.com/AILab-CVC/SEED-Bench
  - Place in: ${DATA_DIR}/seed_bench/

LLaVA-Bench:
  - Already included in eval.zip
  - Located at: ${DATA_DIR}/llava-bench-in-the-wild/

VizWiz:
  - Download from https://vizwiz.org/tasks-and-datasets/vqa/
  - Place in: ${DATA_DIR}/vizwiz/test/

EOF

echo "Expected directory structure after setup:"
echo ""
echo "$DATA_DIR/"
echo "├── vqav2/"
echo "│   ├── test2015/"
echo "│   ├── llava_vqav2_mscoco_test-dev2015.jsonl"
echo "│   └── llava_vqav2_mscoco_test2015.jsonl"
echo "├── gqa/"
echo "│   ├── images/"
echo "│   └── llava_gqa_testdev_balanced.jsonl"
echo "├── textvqa/"
echo "│   ├── train_images/"
echo "│   ├── llava_textvqa_val_v051_ocr.jsonl"
echo "│   └── TextVQA_0.5.1_val.json"
echo "├── pope/"
echo "│   ├── val2014/"
echo "│   ├── coco/"
echo "│   └── llava_pope_test.jsonl"
echo "├── scienceqa/"
echo "│   ├── images/test/"
echo "│   ├── pid_splits.json"
echo "│   ├── problems.json"
echo "│   └── llava_test_CQM-A.json"
echo "├── MME/"
echo "│   ├── MME_Benchmark_release_version/"
echo "│   └── llava_mme.jsonl"
echo "├── mmbench/"
echo "│   └── mmbench_dev_20230712.tsv"
echo "├── seed_bench/"
echo "│   └── llava-seed-bench.jsonl"
echo "├── llava-bench-in-the-wild/"
echo "│   ├── images/"
echo "│   ├── questions.jsonl"
echo "│   └── context.jsonl"
echo "└── vizwiz/"
echo "    ├── test/"
echo "    └── llava_test.jsonl"
echo ""
echo "Setup complete. Download the datasets above and place them in the correct directories."
