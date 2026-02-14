"""Batch VQA inference engine using DataLoader-based processing.

This module provides the primary inference pipeline for running LLaVA model
predictions on benchmark question files. It supports multi-GPU parallelism
through chunk-based splitting, where each GPU processes a subset of questions
independently.

Usage:
    python -m src.inference.vqa_loader \
        --model-path liuhaotian/llava-v1.5-13b \
        --question-file ./playground/data/eval/textvqa/llava_textvqa_val_v051_ocr.jsonl \
        --image-folder ./playground/data/eval/textvqa/train_images \
        --answers-file ./outputs/textvqa_answers.jsonl \
        --temperature 0 \
        --conv-mode vicuna_v1
"""

import argparse
import json
import logging
import os
from typing import List, Optional, Tuple

import shortuuid
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from llava.constants import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IMAGE_TOKEN,
    IMAGE_TOKEN_INDEX,
)
from llava.conversation import conv_templates
from llava.mm_utils import (
    get_model_name_from_path,
    process_images,
    tokenizer_image_token,
)
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init

from src.utils.chunk_utils import get_chunk

logger = logging.getLogger(__name__)


class CustomDataset(Dataset):
    """Dataset for batch VQA inference over JSONL question files.

    Each item in the dataset corresponds to a single question, loading
    and preprocessing the associated image and constructing the conversation
    prompt with the appropriate template.

    Args:
        questions: List of question dicts with 'image' and 'text' keys.
        image_folder: Path to directory containing benchmark images.
        tokenizer: The model's tokenizer.
        image_processor: The CLIP image processor.
        model_config: Model configuration object.
        conv_mode: Conversation template name (e.g., 'vicuna_v1').
    """

    def __init__(
        self,
        questions: List[dict],
        image_folder: str,
        tokenizer,
        image_processor,
        model_config,
        conv_mode: str = "llava_v1",
    ) -> None:
        self.questions = questions
        self.image_folder = image_folder
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.model_config = model_config
        self.conv_mode = conv_mode

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
        line = self.questions[index]
        image_file = line["image"]
        qs = line["text"]

        if self.model_config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + "\n" + qs

        conv = conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        image = Image.open(os.path.join(self.image_folder, image_file)).convert("RGB")
        image_tensor = process_images([image], self.image_processor, self.model_config)[0]
        input_ids = tokenizer_image_token(
            prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        )

        return input_ids, image_tensor, image.size

    def __len__(self) -> int:
        return len(self.questions)


def collate_fn(batch):
    """Collate function for DataLoader that stacks tensors from individual samples."""
    input_ids, image_tensors, image_sizes = zip(*batch)
    input_ids = torch.stack(input_ids, dim=0)
    image_tensors = torch.stack(image_tensors, dim=0)
    return input_ids, image_tensors, image_sizes


def create_data_loader(
    questions: List[dict],
    image_folder: str,
    tokenizer,
    image_processor,
    model_config,
    conv_mode: str = "llava_v1",
    batch_size: int = 1,
    num_workers: int = 4,
) -> DataLoader:
    """Create a DataLoader for batch VQA inference.

    Args:
        questions: List of question dicts.
        image_folder: Path to image directory.
        tokenizer: The model's tokenizer.
        image_processor: CLIP image processor.
        model_config: Model configuration.
        conv_mode: Conversation template name.
        batch_size: Batch size (must be 1).
        num_workers: Number of data loading workers.

    Returns:
        A DataLoader yielding (input_ids, image_tensors, image_sizes) batches.
    """
    assert batch_size == 1, "batch_size must be 1 for VQA inference"
    dataset = CustomDataset(
        questions, image_folder, tokenizer, image_processor, model_config, conv_mode
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        collate_fn=collate_fn,
    )


def eval_model(args: argparse.Namespace) -> None:
    """Run model inference on a benchmark question file.

    Loads the LLaVA model, iterates through the question file (optionally
    restricted to a specific chunk for multi-GPU parallelism), and writes
    answers as JSONL.

    Args:
        args: Parsed command-line arguments containing model path,
              question file, image folder, output path, and generation params.
    """
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)

    logger.info("Loading model from %s", model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, args.model_base, model_name
    )

    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    logger.info("Processing %d questions (chunk %d/%d)", len(questions), args.chunk_idx, args.num_chunks)

    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")

    if "plain" in model_name and "finetune" not in model_name.lower() and "mmtag" not in args.conv_mode:
        args.conv_mode = args.conv_mode + "_mmtag"
        logger.warning(
            "Plain model detected without mmtag prompt, auto switching to %s",
            args.conv_mode,
        )

    data_loader = create_data_loader(
        questions, args.image_folder, tokenizer, image_processor, model.config, args.conv_mode
    )

    for (input_ids, image_tensor, image_sizes), line in tqdm(
        zip(data_loader, questions), total=len(questions), desc="Inference"
    ):
        idx = line["question_id"]
        cur_prompt = line["text"]

        input_ids = input_ids.to(device="cuda", non_blocking=True)

        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                images=image_tensor.to(dtype=torch.float16, device="cuda", non_blocking=True),
                image_sizes=image_sizes,
                do_sample=True if args.temperature > 0 else False,
                temperature=args.temperature,
                top_p=args.top_p,
                num_beams=args.num_beams,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
            )

        outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        ans_id = shortuuid.uuid()
        ans_file.write(
            json.dumps(
                {
                    "question_id": idx,
                    "prompt": cur_prompt,
                    "text": outputs,
                    "answer_id": ans_id,
                    "model_id": model_name,
                    "metadata": {},
                }
            )
            + "\n"
        )

    ans_file.close()
    logger.info("Answers written to %s", answers_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run LLaVA batch inference on a benchmark question file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model-path", type=str, required=True, help="HuggingFace model path or local checkpoint")
    parser.add_argument("--model-base", type=str, default=None, help="Base model path (for LoRA models)")
    parser.add_argument("--image-folder", type=str, required=True, help="Directory containing benchmark images")
    parser.add_argument("--question-file", type=str, required=True, help="JSONL file with questions")
    parser.add_argument("--answers-file", type=str, required=True, help="Output JSONL file for answers")
    parser.add_argument("--conv-mode", type=str, default="llava_v1", help="Conversation template name")
    parser.add_argument("--num-chunks", type=int, default=1, help="Number of chunks for multi-GPU parallelism")
    parser.add_argument("--chunk-idx", type=int, default=0, help="Index of this chunk (0-based)")
    parser.add_argument("--temperature", type=float, default=0, help="Sampling temperature (0 = greedy)")
    parser.add_argument("--top_p", type=float, default=None, help="Top-p sampling parameter")
    parser.add_argument("--num_beams", type=int, default=1, help="Number of beams for beam search")
    parser.add_argument("--max_new_tokens", type=int, default=128, help="Maximum new tokens to generate")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    eval_model(args)
