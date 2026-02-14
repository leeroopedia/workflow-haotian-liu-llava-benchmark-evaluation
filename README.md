# LLaVA Benchmark Evaluation

> Systematic evaluation of LLaVA vision-language models across 12+ multimodal benchmarks with multi-GPU parallel inference and automated metric computation.

## Overview

### What is this?

This project provides a complete evaluation pipeline for measuring the quality of [LLaVA](https://github.com/haotian-liu/LLaVA) (Large Language and Vision Assistant) models across standard vision-language benchmarks. It takes a trained LLaVA model checkpoint, runs inference on benchmark question sets, and computes accuracy metrics — giving you a clear picture of how well your model performs on tasks like visual question answering, hallucination detection, and multi-choice reasoning.

### Why use this?

Evaluating a multimodal model properly requires running inference across many different benchmarks, each with their own data formats, evaluation protocols, and submission requirements. Doing this manually is tedious and error-prone. This pipeline automates the entire process: parallel GPU inference, result formatting, metric computation, and score aggregation — so you can focus on model development instead of evaluation boilerplate.

### When to use this?

Use this workflow when you:
- Have a trained LLaVA model checkpoint and want to measure its performance
- Need to compare your model against published baselines
- Want to prepare submissions for public leaderboards (VQAv2, MMBench, VizWiz)
- Are running ablation studies and need consistent evaluation across benchmarks

**Supported benchmarks:**
- **Short-answer VQA:** VQAv2, TextVQA, VizWiz
- **Structured VQA:** GQA
- **Hallucination detection:** POPE
- **Multi-choice reasoning:** MMBench, ScienceQA, SEED-Bench
- **Perception:** MME
- **Open-ended generation:** LLaVA-Bench (GPT-4 judged), MM-Vet
- **Quality understanding:** Q-Bench

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU(s) with sufficient VRAM (16GB+ recommended per GPU)
- A trained LLaVA model checkpoint (e.g., `liuhaotian/llava-v1.5-13b`)
- The [LLaVA package](https://github.com/haotian-liu/LLaVA) installed in your environment

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-haotian-liu-llava-benchmark-evaluation.git
cd workflow-haotian-liu-llava-benchmark-evaluation
pip install -r requirements.txt
```

You also need LLaVA installed in your environment:

```bash
pip install git+https://github.com/haotian-liu/LLaVA.git
```

### Basic Usage

```bash
# 1. Set up evaluation data
bash scripts/download_eval_data.sh

# 2. Run a single benchmark (e.g., POPE on one GPU)
python -m src.inference.vqa_loader \
    --model-path liuhaotian/llava-v1.5-13b \
    --question-file ./playground/data/eval/pope/llava_pope_test.jsonl \
    --image-folder ./playground/data/eval/pope/val2014 \
    --answers-file ./playground/data/eval/pope/answers/llava-v1.5-13b.jsonl \
    --temperature 0 \
    --conv-mode vicuna_v1

# 3. Compute POPE metrics
python -m src.metrics.pope_eval \
    --annotation-dir ./playground/data/eval/pope/coco \
    --question-file ./playground/data/eval/pope/llava_pope_test.jsonl \
    --result-file ./playground/data/eval/pope/answers/llava-v1.5-13b.jsonl
```

---

## Project Structure

```
workflow-haotian-liu-llava-benchmark-evaluation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── benchmarks.yaml          # Benchmark paths and default parameters
├── src/
│   ├── __init__.py
│   ├── inference/                # Model inference engines
│   │   ├── __init__.py
│   │   └── vqa_loader.py        # DataLoader-based batch inference
│   ├── metrics/                  # Metric computation per benchmark
│   │   ├── __init__.py
│   │   ├── pope_eval.py         # POPE hallucination metrics
│   │   ├── textvqa_eval.py      # TextVQA accuracy
│   │   ├── scienceqa_eval.py    # ScienceQA with IMG-accuracy
│   │   └── gpt_review.py       # GPT-4 review score aggregation
│   ├── formatting/              # Result formatters for submission
│   │   ├── __init__.py
│   │   ├── vqav2_formatter.py   # VQAv2 EvalAI format
│   │   ├── mmbench_formatter.py # MMBench Excel format
│   │   └── gqa_formatter.py     # GQA official format
│   └── utils/                   # Shared utilities
│       ├── __init__.py
│       ├── answer_processor.py  # VQA answer normalization (M4C)
│       └── chunk_utils.py       # Multi-GPU data splitting
└── scripts/
    ├── download_eval_data.sh    # Data setup instructions
    ├── run_benchmark.sh         # Single benchmark with multi-GPU
    └── run_evaluation.py        # Full pipeline orchestrator
```

**Why this structure?** Evaluation pipelines have three distinct concerns: running inference, computing metrics, and formatting results for submission. Separating these into `inference/`, `metrics/`, and `formatting/` makes it easy to run each step independently, swap out components, and add new benchmarks without touching unrelated code.

---

## Configuration

Edit `config/benchmarks.yaml` to customize paths and parameters.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.model_path` | HuggingFace model ID or local checkpoint path | `liuhaotian/llava-v1.5-13b` |
| `model.conv_mode` | Conversation template name | `vicuna_v1` |
| `generation.temperature` | Sampling temperature (0 = greedy/deterministic) | `0` |
| `generation.max_new_tokens` | Maximum tokens to generate per answer | `128` |
| `inference.num_chunks` | Number of GPU chunks for parallel inference | `1` |

---

## Detailed Usage

### Step 1: Download Evaluation Data

Run the setup script to see detailed download instructions for each benchmark:

```bash
bash scripts/download_eval_data.sh
```

Each benchmark requires its own image dataset. The eval.zip package from LLaVA provides the standardized question files and directory structure.

### Step 2: Run Multi-GPU Inference

Use the benchmark runner script for automatic GPU parallelism:

```bash
# Multi-GPU (uses all GPUs in CUDA_VISIBLE_DEVICES)
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_benchmark.sh \
    --model-path liuhaotian/llava-v1.5-13b \
    --benchmark vqav2

# Single GPU
bash scripts/run_benchmark.sh \
    --model-path liuhaotian/llava-v1.5-13b \
    --benchmark textvqa
```

Or run inference directly for fine-grained control:

```bash
python -m src.inference.vqa_loader \
    --model-path liuhaotian/llava-v1.5-13b \
    --question-file ./playground/data/eval/textvqa/llava_textvqa_val_v051_ocr.jsonl \
    --image-folder ./playground/data/eval/textvqa/train_images \
    --answers-file ./outputs/textvqa_answers.jsonl \
    --temperature 0 \
    --num-chunks 4 \
    --chunk-idx 0
```

### Step 3: Format Results for Submission

Some benchmarks require specific formats for their evaluation servers:

```bash
# VQAv2 (for EvalAI)
python -m src.formatting.vqav2_formatter \
    --dir ./playground/data/eval/vqav2 \
    --ckpt llava-v1.5-13b \
    --split llava_vqav2_mscoco_test-dev2015

# MMBench (Excel for leaderboard)
python -m src.formatting.mmbench_formatter \
    --annotation-file ./playground/data/eval/mmbench/mmbench_dev_20230712.tsv \
    --result-dir ./playground/data/eval/mmbench/answers \
    --upload-dir ./uploads \
    --experiment llava-v1.5-13b

# GQA (JSON for official eval scripts)
python -m src.formatting.gqa_formatter \
    --src ./playground/data/eval/gqa/answers/llava-v1.5-13b/merge.jsonl \
    --dst ./playground/data/eval/gqa/answers/llava-v1.5-13b/testdev_balanced_predictions.json
```

### Step 4: Compute Metrics

Run benchmark-specific evaluation scripts for locally-scored benchmarks:

```bash
# TextVQA accuracy
python -m src.metrics.textvqa_eval \
    --annotation-file ./playground/data/eval/textvqa/TextVQA_0.5.1_val.json \
    --result-file ./playground/data/eval/textvqa/answers/llava-v1.5-13b.jsonl

# POPE (hallucination metrics)
python -m src.metrics.pope_eval \
    --annotation-dir ./playground/data/eval/pope/coco \
    --question-file ./playground/data/eval/pope/llava_pope_test.jsonl \
    --result-file ./playground/data/eval/pope/answers/llava-v1.5-13b.jsonl

# ScienceQA (with multimodal breakdown)
python -m src.metrics.scienceqa_eval \
    --base-dir ./playground/data/eval/scienceqa \
    --result-file ./playground/data/eval/scienceqa/answers/llava-v1.5-13b.jsonl \
    --output-file ./outputs/scienceqa_output.json \
    --output-result ./outputs/scienceqa_result.json
```

### Step 5: Aggregate GPT-4 Review Scores

For GPT-4-judged benchmarks (LLaVA-Bench, MM-Vet):

```bash
python -m src.metrics.gpt_review \
    --dir ./playground/data/eval/llava-bench-in-the-wild/reviews \
    --version 0613
```

### Full Pipeline

Run everything at once with the orchestrator:

```bash
python scripts/run_evaluation.py \
    --model-path liuhaotian/llava-v1.5-13b \
    --benchmarks textvqa pope scienceqa \
    --data-dir ./playground/data/eval
```

---

## References

- [LLaVA: Large Language and Vision Assistant](https://github.com/haotian-liu/LLaVA) — Original repository
- [LLaVA Evaluation Guide](https://github.com/haotian-liu/LLaVA/blob/main/docs/Evaluation.md) — Official evaluation documentation
- [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485) — LLaVA paper (NeurIPS 2023)
- [Improved Baselines with Visual Instruction Tuning](https://arxiv.org/abs/2310.03744) — LLaVA-1.5 paper

---

## License

This project is licensed under the Apache License 2.0, following the original LLaVA repository.
