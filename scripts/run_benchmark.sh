#!/bin/bash
# Run a single benchmark evaluation with multi-GPU inference.
#
# This script handles the full pipeline for one benchmark:
# 1. Split questions across available GPUs
# 2. Run parallel inference on each GPU
# 3. Merge chunk results into a single file
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_benchmark.sh \
#       --model-path liuhaotian/llava-v1.5-13b \
#       --benchmark textvqa
#
#   # Single GPU:
#   bash scripts/run_benchmark.sh \
#       --model-path liuhaotian/llava-v1.5-13b \
#       --benchmark pope

set -e

# Parse arguments
MODEL_PATH=""
BENCHMARK=""
DATA_DIR="./playground/data/eval"
CONV_MODE="vicuna_v1"
TEMPERATURE=0
MAX_TOKENS=128

while [[ $# -gt 0 ]]; do
    case $1 in
        --model-path) MODEL_PATH="$2"; shift 2 ;;
        --benchmark) BENCHMARK="$2"; shift 2 ;;
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --conv-mode) CONV_MODE="$2"; shift 2 ;;
        --temperature) TEMPERATURE="$2"; shift 2 ;;
        --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

if [ -z "$MODEL_PATH" ] || [ -z "$BENCHMARK" ]; then
    echo "Usage: bash scripts/run_benchmark.sh --model-path <path> --benchmark <name>"
    echo ""
    echo "Supported benchmarks: vqav2, gqa, textvqa, pope, scienceqa, mme, mmbench, seed, vizwiz"
    exit 1
fi

# Detect GPUs
gpu_list="${CUDA_VISIBLE_DEVICES:-0}"
IFS=',' read -ra GPULIST <<< "$gpu_list"
CHUNKS=${#GPULIST[@]}

CKPT=$(basename "$MODEL_PATH")

echo "=== LLaVA Benchmark Evaluation ==="
echo "Model: $MODEL_PATH"
echo "Benchmark: $BENCHMARK"
echo "GPUs: $CHUNKS (${gpu_list})"
echo "Temperature: $TEMPERATURE"
echo "=================================="

# Set benchmark-specific paths
case $BENCHMARK in
    vqav2)
        QUESTION_FILE="$DATA_DIR/vqav2/llava_vqav2_mscoco_test-dev2015.jsonl"
        IMAGE_FOLDER="$DATA_DIR/vqav2/test2015"
        ANSWERS_DIR="$DATA_DIR/vqav2/answers/llava_vqav2_mscoco_test-dev2015/$CKPT"
        ;;
    gqa)
        QUESTION_FILE="$DATA_DIR/gqa/llava_gqa_testdev_balanced.jsonl"
        IMAGE_FOLDER="$DATA_DIR/gqa/images"
        ANSWERS_DIR="$DATA_DIR/gqa/answers/$CKPT"
        ;;
    textvqa)
        QUESTION_FILE="$DATA_DIR/textvqa/llava_textvqa_val_v051_ocr.jsonl"
        IMAGE_FOLDER="$DATA_DIR/textvqa/train_images"
        ANSWERS_DIR="$DATA_DIR/textvqa/answers"
        ;;
    pope)
        QUESTION_FILE="$DATA_DIR/pope/llava_pope_test.jsonl"
        IMAGE_FOLDER="$DATA_DIR/pope/val2014"
        ANSWERS_DIR="$DATA_DIR/pope/answers"
        ;;
    scienceqa)
        QUESTION_FILE="$DATA_DIR/scienceqa/llava_test_CQM-A.json"
        IMAGE_FOLDER="$DATA_DIR/scienceqa/images/test"
        ANSWERS_DIR="$DATA_DIR/scienceqa/answers"
        ;;
    mme)
        QUESTION_FILE="$DATA_DIR/MME/llava_mme.jsonl"
        IMAGE_FOLDER="$DATA_DIR/MME/MME_Benchmark_release_version"
        ANSWERS_DIR="$DATA_DIR/MME/answers"
        ;;
    mmbench)
        QUESTION_FILE="$DATA_DIR/mmbench/mmbench_dev_20230712.tsv"
        IMAGE_FOLDER="$DATA_DIR/mmbench/images"
        ANSWERS_DIR="$DATA_DIR/mmbench/answers"
        ;;
    seed)
        QUESTION_FILE="$DATA_DIR/seed_bench/llava-seed-bench.jsonl"
        IMAGE_FOLDER="$DATA_DIR/seed_bench"
        ANSWERS_DIR="$DATA_DIR/seed_bench/answers"
        ;;
    vizwiz)
        QUESTION_FILE="$DATA_DIR/vizwiz/llava_test.jsonl"
        IMAGE_FOLDER="$DATA_DIR/vizwiz/test"
        ANSWERS_DIR="$DATA_DIR/vizwiz/answers"
        ;;
    *)
        echo "Unknown benchmark: $BENCHMARK"
        exit 1
        ;;
esac

mkdir -p "$ANSWERS_DIR"

# Run multi-GPU parallel inference
echo "Starting inference..."
if [ "$CHUNKS" -gt 1 ]; then
    for IDX in $(seq 0 $((CHUNKS-1))); do
        CUDA_VISIBLE_DEVICES=${GPULIST[$IDX]} python -m src.inference.vqa_loader \
            --model-path "$MODEL_PATH" \
            --question-file "$QUESTION_FILE" \
            --image-folder "$IMAGE_FOLDER" \
            --answers-file "$ANSWERS_DIR/${CHUNKS}_${IDX}.jsonl" \
            --num-chunks "$CHUNKS" \
            --chunk-idx "$IDX" \
            --temperature "$TEMPERATURE" \
            --max_new_tokens "$MAX_TOKENS" \
            --conv-mode "$CONV_MODE" &
    done
    wait

    # Merge chunk files
    output_file="$ANSWERS_DIR/merge.jsonl"
    > "$output_file"
    for IDX in $(seq 0 $((CHUNKS-1))); do
        cat "$ANSWERS_DIR/${CHUNKS}_${IDX}.jsonl" >> "$output_file"
    done
    echo "Merged results to $output_file"
else
    # Single GPU
    python -m src.inference.vqa_loader \
        --model-path "$MODEL_PATH" \
        --question-file "$QUESTION_FILE" \
        --image-folder "$IMAGE_FOLDER" \
        --answers-file "$ANSWERS_DIR/$CKPT.jsonl" \
        --temperature "$TEMPERATURE" \
        --max_new_tokens "$MAX_TOKENS" \
        --conv-mode "$CONV_MODE"
    echo "Results saved to $ANSWERS_DIR/$CKPT.jsonl"
fi

echo "Inference complete for $BENCHMARK."
