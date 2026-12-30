#!/usr/bin/env python3
"""Offline CPU evaluator comparing predictions.jsonl against verified gold_records.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mnemon_ocr.dataset import read_jsonl, write_jsonl
from mnemon_ocr.metrics import evaluate_page, summarize_evaluations
from mnemon_ocr.schema import BillExtraction, parse_bill_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OCR predictions against gold labels.")
    parser.add_argument("--gold", required=True, help="Path to gold records JSONL")
    parser.add_argument("--predictions", required=True, help="Path to predictions.jsonl")
    parser.add_argument("--output-json", default=None, help="Optional summary metrics.json path")
    parser.add_argument("--per-page-jsonl", default=None, help="Optional per-page breakdown JSONL")
    args = parser.parse_args()

    gold_rows = read_jsonl(args.gold)
    pred_rows = read_jsonl(args.predictions)
    pred_by_id = {str(r["page_id"]): r for r in pred_rows}

    page_evals = []
    for g in gold_rows:
        page_id = str(g["page_id"])
        gold_bill = BillExtraction.model_validate(g["bill"])
        p = pred_by_id.get(page_id)
        if p is None:
            page_evals.append(evaluate_page(page_id, gold_bill, None, parse_error="Missing prediction"))
            continue

        parsed_raw = p.get("parsed")
        parse_err = p.get("parse_error")
        if isinstance(parsed_raw, dict):
            pred_bill = BillExtraction.model_validate(parsed_raw)
        elif isinstance(p.get("raw_text"), str):
            pred_bill, parse_err = parse_bill_json(p["raw_text"])
        else:
            pred_bill = None

        page_evals.append(evaluate_page(page_id, gold_bill, pred_bill, parse_error=parse_err))

    summary = summarize_evaluations(page_evals)
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.per_page_jsonl:
        write_jsonl(args.per_page_jsonl, [e.to_dict() for e in page_evals])

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
