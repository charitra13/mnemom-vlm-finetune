"""LoRA / QLoRA fine-tuning runner for Qwen2.5-VL / Qwen3-VL on handwritten bills."""

from __future__ import annotations

import argparse
import io
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageEnhance

from .dataset import load_rgb_image, read_jsonl

_PROJECTOR_HINTS = ("merger", "multi_modal_projector", "mm_projector")
_EXCLUDED_MODULE_HINTS = ("lm_head",)


@dataclass
class LoraTrainConfig:
    model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    use_qlora_4bit: bool = True
    dtype: str = "bfloat16"
    min_pixels: int = 256 * 28 * 28
    max_pixels: int = 1280 * 28 * 28
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    include_vision_projector: bool = True
    num_train_epochs: int = 4
    learning_rate: float = 1.5e-4
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True
    augment: bool = True
    seed: int = 42

    @classmethod
    def from_json(cls, path: str | Path) -> "LoraTrainConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})


def augment_bill_image(image: Image.Image, rng: random.Random) -> Image.Image:
    """Apply mild capture-realistic augmentations (never flips or heavy crops)."""
    out = image
    if rng.random() < 0.7:
        angle = rng.uniform(-2.5, 2.5)
        out = out.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(245, 245, 245))
    if rng.random() < 0.7:
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.90, 1.10))
    if rng.random() < 0.7:
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.90, 1.12))
    if rng.random() < 0.4:
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=rng.randint(75, 95))
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
    return out


def select_lora_target_modules(
    linear_module_names: Iterable[str],
    *,
    llm_suffixes: Iterable[str],
    include_vision_projector: bool = True,
) -> list[str]:
    """Select exact Linear module paths for the LLM backbone and (optionally) vision projector."""
    suffix_set = set(llm_suffixes)
    selected: list[str] = []
    for name in linear_module_names:
        if any(bad in name for bad in _EXCLUDED_MODULE_HINTS):
            continue
        leaf = name.rsplit(".", 1)[-1]
        is_projector = any(hint in name for hint in _PROJECTOR_HINTS)
        is_vision_tower = ("visual." in name or name.startswith("visual.")) and not is_projector
        if is_projector and include_vision_projector:
            selected.append(name)
        elif not is_vision_tower and leaf in suffix_set:
            selected.append(name)
    return sorted(set(selected))


def mask_prompt_labels(
    input_ids: list[int],
    *,
    prompt_length: int,
    pad_token_id: int | None,
    ignored_token_ids: set[int] | None = None,
    attention_mask: list[int] | None = None,
) -> list[int]:
    """Return loss labels with prompt tokens, pad tokens, and image special tokens masked to -100."""
    ignored = set(ignored_token_ids or ())
    if pad_token_id is not None:
        ignored.add(pad_token_id)

    start_offset = 0
    if attention_mask is not None:
        while start_offset < len(attention_mask) and attention_mask[start_offset] == 0:
            start_offset += 1

    labels = list(input_ids)
    cut = min(start_offset + max(0, prompt_length), len(labels))
    for i in range(cut):
        labels[i] = -100
    for i in range(cut, len(labels)):
        if labels[i] in ignored or (attention_mask is not None and attention_mask[i] == 0):
            labels[i] = -100
    return labels


def _collect_image_token_ids(processor: Any) -> set[int]:
    tokenizer = getattr(processor, "tokenizer", processor)
    candidates = [
        "<|image_pad|>",
        "<|video_pad|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<image>",
    ]
    ids: set[int] = set()
    for tok in candidates:
        tok_id = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tok_id, int) and tok_id >= 0 and tok_id != getattr(tokenizer, "unk_token_id", None):
            ids.add(tok_id)
    return ids


def _strip_image_paths(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        content = []
        for part in msg["content"]:
            if part.get("type") == "image":
                content.append({"type": "image"})
            else:
                content.append(part)
        cleaned.append({"role": msg["role"], "content": content})
    return cleaned


def run_lora_training(
    *,
    config: LoraTrainConfig,
    train_file: str | Path,
    val_file: str | Path | None,
    output_dir: str | Path,
) -> Path:
    """Fine-tune a Qwen2.5-VL / Qwen3-VL LoRA adapter on Colab GPU and save to output_dir."""
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import Dataset
    from transformers import AutoProcessor, BitsAndBytesConfig, Trainer, TrainingArguments

    from .inference import _resolve_torch_dtype

    train_records = read_jsonl(train_file)
    if not train_records:
        raise ValueError(f"Training file has 0 records: {train_file}")
    val_records = read_jsonl(val_file) if val_file and Path(val_file).exists() else []

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "train_config.json").write_text(
        json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8"
    )

    torch_dtype = _resolve_torch_dtype(torch, config.dtype)
    model_cls = getattr(
        transformers,
        "AutoModelForImageTextToText",
        getattr(transformers, "Qwen2_5_VLForConditionalGeneration", None),
    )
    if model_cls is None:
        raise RuntimeError(
            "Installed transformers version lacks AutoModelForImageTextToText; upgrade transformers>=4.49."
        )

    processor = AutoProcessor.from_pretrained(
        config.model_id,
        min_pixels=config.min_pixels,
        max_pixels=config.max_pixels,
    )
    if getattr(processor, "tokenizer", None) is not None:
        processor.tokenizer.padding_side = "right"
    pad_token_id = getattr(processor.tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(processor.tokenizer, "eos_token_id", None)
    image_token_ids = _collect_image_token_ids(processor)

    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "torch_dtype": torch_dtype,
    }
    if config.use_qlora_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
        )

    model = model_cls.from_pretrained(config.model_id, **load_kwargs)
    model.config.use_cache = False
    if config.use_qlora_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=config.gradient_checkpointing
        )
    elif config.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    linear_names = [
        name for name, mod in model.named_modules() if isinstance(mod, torch.nn.Linear)
    ]
    resolved_targets = select_lora_target_modules(
        linear_names,
        llm_suffixes=config.target_modules,
        include_vision_projector=config.include_vision_projector,
    )
    if not resolved_targets:
        raise RuntimeError("No target Linear modules matched LoRA configuration.")

    peft_cfg = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=resolved_targets,
    )
    model = get_peft_model(model, peft_cfg)
    model.print_trainable_parameters()

    class BillSftDataset(Dataset):
        def __init__(self, rows: list[dict[str, Any]], *, do_augment: bool) -> None:
            self.rows = rows
            self.do_augment = do_augment

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            rec = self.rows[idx]
            return {
                "page_id": rec["page_id"],
                "image_path": rec["image_path"],
                "messages": rec["messages"],
                "augment": self.do_augment,
            }

    rng = random.Random(config.seed)

    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        images: list[Image.Image] = []
        full_texts: list[str] = []
        prompt_lengths: list[int] = []

        for item in batch:
            img = load_rgb_image(item["image_path"])
            if item["augment"]:
                img = augment_bill_image(img, rng)
            images.append(img)

            msgs = _strip_image_paths(item["messages"])
            full_text = processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            prompt_text = processor.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True
            )
            prompt_inputs = processor(
                text=[prompt_text],
                images=[img],
                padding=False,
                return_tensors="pt",
            )
            prompt_lengths.append(int(prompt_inputs["input_ids"].shape[1]))
            full_texts.append(full_text)

        model_inputs = processor(
            text=full_texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )
        labels_list: list[list[int]] = []
        attn_masks = model_inputs.get("attention_mask")
        for row_idx, prompt_len in enumerate(prompt_lengths):
            ids = model_inputs["input_ids"][row_idx].tolist()
            mask = attn_masks[row_idx].tolist() if attn_masks is not None else None
            labels_list.append(
                mask_prompt_labels(
                    ids,
                    prompt_length=prompt_len,
                    pad_token_id=pad_token_id,
                    ignored_token_ids=image_token_ids,
                    attention_mask=mask,
                )
            )
        model_inputs["labels"] = torch.tensor(labels_list, dtype=torch.long)
        return model_inputs

    has_val = len(val_records) > 0
    training_args = TrainingArguments(
        output_dir=str(out_path / "checkpoints"),
        num_train_epochs=config.num_train_epochs,
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        max_grad_norm=config.max_grad_norm,
        bf16=config.dtype.lower() in {"bfloat16", "bf16"},
        fp16=config.dtype.lower() in {"float16", "fp16"},
        logging_steps=5,
        save_strategy="epoch",
        eval_strategy="epoch" if has_val else "no",
        load_best_model_at_end=has_val,
        metric_for_best_model="eval_loss" if has_val else None,
        save_total_limit=2,
        remove_unused_columns=False,
        report_to="none",
        seed=config.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=BillSftDataset(train_records, do_augment=config.augment),
        eval_dataset=BillSftDataset(val_records, do_augment=False) if has_val else None,
        data_collator=collate_fn,
    )
    trainer.train()

    adapter_dir = out_path / "adapter"
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))
    return adapter_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a Qwen-VL LoRA adapter on bill pages.")
    parser.add_argument("--config", required=True, help="Path to LoRA training JSON config")
    parser.add_argument("--train-file", required=True, help="Path to train.jsonl chat dataset")
    parser.add_argument("--val-file", default=None, help="Optional path to val.jsonl chat dataset")
    parser.add_argument("--output-dir", required=True, help="Directory to write checkpoints & adapter")
    parser.add_argument("--model-id", default=None, help="Override base model_id from config")
    parser.add_argument("--epochs", type=int, default=None, help="Override num_train_epochs")
    parser.add_argument("--no-qlora", action="store_true", help="Disable 4-bit QLoRA (use BF16 LoRA)")
    args = parser.parse_args()

    cfg = LoraTrainConfig.from_json(args.config)
    if args.model_id:
        cfg.model_id = args.model_id
    if args.epochs is not None:
        cfg.num_train_epochs = args.epochs
    if args.no_qlora:
        cfg.use_qlora_4bit = False

    adapter_dir = run_lora_training(
        config=cfg,
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
    )
    print(f"Saved LoRA adapter to: {adapter_dir}")


if __name__ == "__main__":
    main()
