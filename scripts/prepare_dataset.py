#!/usr/bin/env python3
"""Validate verified labels, split leak-free by page/group, and export Qwen-VL chat JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mnemon_ocr.arithmetic import check_bill_arithmetic
from mnemon_ocr.dataset import read_jsonl, split_records, to_qwen_vl_example, write_jsonl
from mnemon_ocr.label_helper import compile_verified_labels
from mnemon_ocr.schema import BillExtraction


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare page-level train/val/test splits and VLM chat JSONL."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--gold", help="Path to verified gold_labels.jsonl")
    src.add_argument(
        "--drafts-dir",
        help="Directory of per-page review JSON drafts to compile into gold_labels.jsonl first",
    )
    parser.add_argument("--output-dir", required=True, help="Directory to write split files")
    parser.add_argument("--test-count", type=int, default=None, help="Exact number of test pages")
    parser.add_argument("--val-count", type=int, default=None, help="Exact number of validation pages")
    parser.add_argument("--test-ratio", type=float, default=0.2, help="Test ratio if --test-count omitted")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Val ratio if --val-count omitted")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split seed")
    parser.add_argument(
        "--include-pending",
        action="store_true",
        help="When using --drafts-dir, include drafts not yet marked status='verified'",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.drafts_dir:
        gold_path = out_dir / "gold_labels.jsonl"
        compile_stats = compile_verified_labels(
            args.drafts_dir,
            gold_path,
            require_verified_status=not args.include_pending,
        )
        print("Compiled drafts:", json.dumps(compile_stats, indent=2))
    else:
        gold_path = Path(args.gold)

    raw_records = read_jsonl(gold_path)
    validated: list[dict] = []
    arithmetic_flagged = 0
    for rec in raw_records:
        bill = BillExtraction.model_validate(rec["bill"])
        report = check_bill_arithmetic(bill)
        if not report.ok:
            arithmetic_flagged += 1
        validated.append(
            {
                "page_id": str(rec["page_id"]),
                "image_path": str(rec["image_path"]),
                "group_id": rec.get("group_id"),
                "bill": bill.model_dump(mode="json"),
            }
        )

    splits = split_records(
        validated,
        test_count=args.test_count,
        val_count=args.val_count,
        test_ratio=args.test_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    for split_name, rows in splits.items():
        write_jsonl(out_dir / f"{split_name}_records.jsonl", rows)
        chat_rows = [
            to_qwen_vl_example(
                page_id=r["page_id"],
                image_path=r["image_path"],
                bill=BillExtraction.model_validate(r["bill"]),
            )
            for r in rows
        ]
        write_jsonl(out_dir / f"{split_name}.jsonl", chat_rows)

    summary = {
        "total_gold_pages": len(validated),
        "arithmetic_flagged_pages": arithmetic_flagged,
        "train_pages": len(splits["train"]),
        "val_pages": len(splits["val"]),
        "test_pages": len(splits["test"]),
        "seed": args.seed,
    }
    (out_dir / "split_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
