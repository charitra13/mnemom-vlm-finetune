"""GPU inference runner for Qwen2.5-VL / Qwen3-VL zero-shot and LoRA-adapted bill OCR."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .arithmetic import check_bill_arithmetic
from .dataset import load_rgb_image, read_jsonl
from .schema import SYSTEM_PROMPT, USER_PROMPT, parse_bill_json


@dataclass
class InferenceConfig:
    model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    adapter_path: str | None = None
    dtype: str = "bfloat16"
    load_in_4bit: bool = False
    min_pixels: int = 256 * 28 * 28
    max_pixels: int = 1280 * 28 * 28
    max_new_tokens: int = 2048
    temperature: float = 0.0
    do_sample: bool = False
    limit: int | None = None

    @classmethod
    def from_json(cls, path: str | Path) -> "InferenceConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})


def _resolve_torch_dtype(torch_mod: Any, name: str) -> Any:
    mapping = {
        "bfloat16": torch_mod.bfloat16,
        "bf16": torch_mod.bfloat16,
        "float16": torch_mod.float16,
        "fp16": torch_mod.float16,
        "float32": torch_mod.float32,
        "fp32": torch_mod.float32,
    }
    key = name.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[key]


def load_vlm_for_inference(config: InferenceConfig) -> tuple[Any, Any]:
    """Load base VLM processor + model and optionally attach a trained PEFT LoRA adapter."""
    import torch
    import transformers
    from transformers import AutoProcessor, BitsAndBytesConfig

    model_cls = getattr(
        transformers,
        "AutoModelForImageTextToText",
        getattr(transformers, "Qwen2_5_VLForConditionalGeneration", None),
    )
    if model_cls is None:
        raise RuntimeError(
            "Installed transformers version lacks AutoModelForImageTextToText; upgrade transformers>=4.49."
        )

    torch_dtype = _resolve_torch_dtype(torch, config.dtype)
    processor = AutoProcessor.from_pretrained(
        config.adapter_path or config.model_id,
        min_pixels=config.min_pixels,
        max_pixels=config.max_pixels,
    )

    kwargs: dict[str, Any] = {
        "device_map": "auto",
        "torch_dtype": torch_dtype,
    }
    if config.load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
        )

    model = model_cls.from_pretrained(config.model_id, **kwargs)
    if config.adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, config.adapter_path)

    model.eval()
    return model, processor


def transcribe_image(
    model: Any,
    processor: Any,
    image_path: str | Path,
    *,
    config: InferenceConfig,
    system_prompt: str = SYSTEM_PROMPT,
    user_prompt: str = USER_PROMPT,
) -> tuple[str, float]:
    """Run one forward generation pass on a single bill photo and return (raw_text, elapsed_s)."""
    import torch

    image = load_rgb_image(image_path)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_prompt},
            ],
        },
    ]
    prompt_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(
        text=[prompt_text],
        images=[image],
        padding=True,
        return_tensors="pt",
    )
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": config.max_new_tokens,
        "do_sample": config.do_sample,
    }
    if config.do_sample and config.temperature > 0:
        gen_kwargs["temperature"] = config.temperature

    t0 = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(**inputs, **gen_kwargs)
    elapsed = time.perf_counter() - t0

    prompt_len = inputs["input_ids"].shape[1]
    trimmed = output_ids[:, prompt_len:]
    decoded = processor.batch_decode(
        trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return decoded[0].strip(), round(elapsed, 3)


def run_batch_inference(
    records: list[dict[str, Any]],
    output_jsonl: str | Path,
    *,
    config: InferenceConfig,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Run inference over manifest/gold records and stream results to predictions.jsonl."""
    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    existing: list[dict[str, Any]] = []
    if resume and out_path.exists():
        existing = read_jsonl(out_path)
        done_ids = {str(r["page_id"]) for r in existing}

    todo = [r for r in records if str(r["page_id"]) not in done_ids]
    if config.limit is not None:
        remaining = max(0, config.limit - len(existing))
        todo = todo[:remaining]

    if not todo:
        return existing

    model, processor = load_vlm_for_inference(config)
    results = list(existing)

    mode = "a" if resume and out_path.exists() else "w"
    with out_path.open(mode, encoding="utf-8") as f:
        for idx, rec in enumerate(todo, start=1):
            page_id = str(rec["page_id"])
            image_path = str(rec["image_path"])
            raw_text, elapsed = transcribe_image(model, processor, image_path, config=config)
            bill, parse_error = parse_bill_json(raw_text)
            arith = check_bill_arithmetic(bill).to_dict() if bill is not None else None

            row = {
                "page_id": page_id,
                "image_path": image_path,
                "group_id": rec.get("group_id"),
                "model_id": config.model_id,
                "adapter_path": config.adapter_path,
                "elapsed_s": elapsed,
                "raw_text": raw_text,
                "parse_error": parse_error,
                "parsed": bill.model_dump(mode="json") if bill is not None else None,
                "arithmetic": arith,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            results.append(row)
            status = "OK" if parse_error is None else f"PARSE_ERR: {parse_error[:60]}"
            print(f"[{idx}/{len(todo)}] {page_id} ({elapsed:.2f}s) -> {status}")

    return results
