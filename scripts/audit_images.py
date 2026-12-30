#!/usr/bin/env python3
"""Audit a directory of raw bill photos and generate manifest.jsonl + summary JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mnemon_ocr.dataset import MIN_RECOMMENDED_LONG_EDGE, audit_image_dir, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit raw bill images and write a manifest.")
    parser.add_argument("--raw-dir", required=True, help="Directory containing raw bill images")
    parser.add_argument("--output", required=True, help="Output manifest.jsonl path")
    parser.add_argument(
        "--summary-out",
        default=None,
        help="Optional path for audit summary JSON (defaults to <output_dir>/audit_summary.json)",
    )
    parser.add_argument(
        "--min-long-edge",
        type=int,
        default=MIN_RECOMMENDED_LONG_EDGE,
        help="Flag images whose long edge is below this pixel count",
    )
    parser.add_argument(
        "--skip-corrupt",
        action="store_true",
        help="Exclude corrupt images from the written manifest.jsonl",
    )
    parser.add_argument(
        "--dedupe",
        action="store_true",
        help="Exclude exact SHA-256 duplicate photos from the written manifest.jsonl",
    )
    args = parser.parse_args()

    rows, summary = audit_image_dir(args.raw_dir, min_long_edge=args.min_long_edge)
    out_rows = [
        r.to_dict()
        for r in rows
        if (not args.skip_corrupt or r.error is None)
        and (not args.dedupe or r.duplicate_of is None)
    ]

    out_path = Path(args.output)
    write_jsonl(out_path, out_rows)

    summary_path = Path(args.summary_out) if args.summary_out else out_path.parent / "audit_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary["manifest_rows_written"] = len(out_rows)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
