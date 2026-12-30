"""Human-in-the-loop pre-labeling export and verified gold-label compilation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .arithmetic import check_bill_arithmetic
from .dataset import read_jsonl, write_jsonl
from .schema import BillExtraction


def export_review_drafts(
    predictions_jsonl: str | Path,
    drafts_dir: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, int]:
    """Write one pretty-printed JSON draft per page with arithmetic warnings for human verification."""
    out_dir = Path(drafts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(predictions_jsonl)

    written = 0
    skipped = 0
    flagged = 0

    for rec in rows:
        page_id = str(rec["page_id"])
        target = out_dir / f"{page_id}.json"
        if target.exists() and not overwrite:
            skipped += 1
            continue

        parsed_raw = rec.get("parsed")
        bill = BillExtraction.model_validate(parsed_raw) if isinstance(parsed_raw, dict) else BillExtraction()
        arith = check_bill_arithmetic(bill)
        if arith.needs_review or rec.get("parse_error"):
            flagged += 1

        payload: dict[str, Any] = {
            "page_id": page_id,
            "image_path": rec["image_path"],
            "group_id": rec.get("group_id"),
            "status": "pending",
            "bill": bill.model_dump(mode="json"),
            "_review": {
                "parse_error": rec.get("parse_error"),
                "arithmetic": arith.to_dict(),
            },
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        written += 1

    return {"written": written, "skipped": skipped, "flagged_for_review": flagged}


def compile_verified_labels(
    drafts_dir: str | Path,
    output_jsonl: str | Path,
    *,
    require_verified_status: bool = True,
) -> dict[str, Any]:
    """Validate reviewed per-page JSON files and compile them into a clean gold_labels.jsonl."""
    root = Path(drafts_dir)
    files = sorted(root.glob("*.json"))
    compiled: list[dict[str, Any]] = []
    skipped_pending = 0
    arithmetic_warnings: list[dict[str, Any]] = []

    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        status = str(data.get("status", "pending")).strip().lower()
        if require_verified_status and status != "verified":
            skipped_pending += 1
            continue

        bill = BillExtraction.model_validate(data["bill"])
        arith = check_bill_arithmetic(bill)
        if not arith.ok:
            arithmetic_warnings.append(
                {
                    "page_id": data["page_id"],
                    "file": path.name,
                    "computed_sum": arith.computed_sum,
                    "written_total": arith.written_total,
                    "line_issues": [i.message for i in arith.line_issues],
                }
            )

        compiled.append(
            {
                "page_id": data["page_id"],
                "image_path": data["image_path"],
                "group_id": data.get("group_id"),
                "bill": bill.model_dump(mode="json"),
            }
        )

    write_jsonl(output_jsonl, compiled)
    return {
        "total_files": len(files),
        "compiled": len(compiled),
        "skipped_pending": skipped_pending,
        "arithmetic_warnings": arithmetic_warnings,
    }
