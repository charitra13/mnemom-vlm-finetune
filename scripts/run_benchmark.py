#!/usr/bin/env python3
"""Run zero-shot or LoRA-adapted VLM inference on a manifest or gold split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mnemon_ocr.dataset import read_jsonl, write_jsonl
from mnemon_ocr.inference import InferenceConfig, run_batch_inference
from mnemon_ocr.label_helper import export_review_drafts
from mnemon_ocr.metrics import evaluate_page, summarize_evaluations
from mnemon_ocr.schema import BillExtraction


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VLM inference and optional evaluation.")
    parser.add_argument("--config", required=True, help="Inference config JSON path")
    parser.add_argument("--input", required=True, help="Manifest or gold *_records.jsonl path")
    parser.add_argument("--output-dir", required=True, help="Directory for predictions & metrics")
    parser.add_argument("--model-id", default=None, help="Override model_id from config")
    parser.add_argument("--adapter", default=None, help="Optional path to trained LoRA adapter")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N pages")
    parser.add_argument("--load-in-4bit", action="store_true", help="Load base model in 4-bit NF4")
    parser.add_argument("--no-resume", action="store_true", help="Overwrite existing predictions.jsonl")
    parser.add_argument(
        "--export-drafts-dir",
        default=None,
        help="Optional folder to write per-page human-review JSON drafts from predictions",
    )
    args = parser.parse_args()

    cfg = InferenceConfig.from_json(args.config)
    if args.model_id:
        cfg.model_id = args.model_id
    if args.adapter:
        cfg.adapter_path = args.adapter
    if args.limit is not None:
        cfg.limit = args.limit
    if args.load_in_4bit:
        cfg.load_in_4bit = True

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / "predictions.jsonl"

    records = read_jsonl(args.input)
    predictions = run_batch_inference(
        records,
        predictions_path,
        config=cfg,
        resume=not args.no_resume,
    )

    if args.export_drafts_dir:
        draft_stats = export_review_drafts(predictions_path, args.export_drafts_dir)
        print("Exported review drafts:", json.dumps(draft_stats, indent=2))

    gold_by_id = {
        str(r["page_id"]): BillExtraction.model_validate(r["bill"])
        for r in records
        if isinstance(r.get("bill"), dict)
    }
    if gold_by_id:
        pred_by_id = {str(p["page_id"]): p for p in predictions}
        page_evals = []
        for page_id, gold in gold_by_id.items():
            pred_row = pred_by_id.get(page_id)
            if pred_row is None:
                continue
            parsed_raw = pred_row.get("parsed")
            pred_bill = BillExtraction.model_validate(parsed_raw) if isinstance(parsed_raw, dict) else None
            page_evals.append(
                evaluate_page(
                    page_id,
                    gold,
                    pred_bill,
                    parse_error=pred_row.get("parse_error"),
                )
            )
        summary = summarize_evaluations(page_evals)
        (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        write_jsonl(out_dir / "per_page_eval.jsonl", [e.to_dict() for e in page_evals])
        print("Evaluation summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
