import ast
import json
import random
import subprocess
import sys
from pathlib import Path

from PIL import Image

from mnemon_ocr.dataset import (
    EXIF_ORIENTATION_TAG,
    audit_image_dir,
    load_rgb_image,
    read_jsonl,
    split_records,
    to_qwen_vl_example,
    write_jsonl,
)
from mnemon_ocr.inference import InferenceConfig
from mnemon_ocr.label_helper import compile_verified_labels, export_review_drafts
from mnemon_ocr.schema import BillExtraction, BillLine
from mnemon_ocr.train_lora import (
    LoraTrainConfig,
    augment_bill_image,
    mask_prompt_labels,
    select_lora_target_modules,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_jpg(path: Path, size: tuple[int, int], color: tuple[int, int, int], orientation: int | None = None) -> None:
    img = Image.new("RGB", size, color=color)
    if orientation is not None:
        exif = img.getexif()
        exif[EXIF_ORIENTATION_TAG] = orientation
        img.save(path, format="JPEG", exif=exif)
    else:
        img.save(path, format="JPEG")


def test_audit_images_detects_exif_rotation_duplicates_low_res_and_corrupt(tmp_path: Path):
    raw_dir = tmp_path / "raw_img"
    raw_dir.mkdir()

    # High-res landscape stored with EXIF 6 (90 deg CW) -> effective portrait (1200x1600)
    _make_jpg(raw_dir / "bill_01.jpg", (1600, 1200), (250, 248, 240), orientation=6)
    # Exact duplicate of bill_01
    (raw_dir / "bill_01_copy.jpg").write_bytes((raw_dir / "bill_01.jpg").read_bytes())
    # Low-res image
    _make_jpg(raw_dir / "bill_02_small.jpg", (640, 480), (230, 230, 230))
    # Corrupt image
    (raw_dir / "bill_03_corrupt.jpg").write_bytes(b"not a valid jpeg")

    rows, summary = audit_image_dir(raw_dir, min_long_edge=1200)
    assert summary["total_images"] == 4
    assert summary["valid_images"] == 3
    assert summary["corrupt_images"] == 1
    assert summary["duplicate_images"] == 1
    assert summary["exif_rotated_images"] == 2
    assert summary["low_resolution_images"] == 1

    first = next(r for r in rows if r.relative_path == "bill_01.jpg")
    assert (first.raw_width, first.raw_height) == (1600, 1200)
    assert (first.width, first.height) == (1200, 1600)
    loaded = load_rgb_image(raw_dir / "bill_01.jpg")
    assert loaded.size == (1200, 1600)


def test_split_records_has_zero_group_leakage():
    records = [
        {"page_id": f"p{i}", "image_path": f"/img/p{i}.jpg", "group_id": f"book_{i // 2}"}
        for i in range(20)
    ]
    splits = split_records(records, test_count=4, val_count=2, seed=42)
    assert sum(len(v) for v in splits.values()) == 20

    train_groups = {r["group_id"] for r in splits["train"]}
    val_groups = {r["group_id"] for r in splits["val"]}
    test_groups = {r["group_id"] for r in splits["test"]}
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)


def test_qwen_vl_example_and_review_roundtrip(tmp_path: Path):
    bill = BillExtraction(
        customer_name="Sanjeev",
        invoice_no="232",
        lines=[BillLine(sno=1, qty=100, description="Doms Pen", rate=3.2, amount=320.0)],
        written_total=320.0,
    )
    ex = to_qwen_vl_example(page_id="p1", image_path="/img/p1.jpg", bill=bill)
    assert [m["role"] for m in ex["messages"]] == ["system", "user", "assistant"]
    assert ex["messages"][1]["content"][0]["type"] == "image"

    pred_path = tmp_path / "predictions.jsonl"
    write_jsonl(
        pred_path,
        [
            {
                "page_id": "p1",
                "image_path": "/img/p1.jpg",
                "parsed": bill.model_dump(mode="json"),
                "parse_error": None,
            }
        ],
    )
    drafts_dir = tmp_path / "drafts"
    stats = export_review_drafts(pred_path, drafts_dir)
    assert stats["written"] == 1

    # Pending drafts are skipped when require_verified_status=True
    gold_path = tmp_path / "gold.jsonl"
    res_pending = compile_verified_labels(drafts_dir, gold_path, require_verified_status=True)
    assert res_pending["compiled"] == 0
    assert res_pending["skipped_pending"] == 1

    # Mark verified and compile
    draft_file = drafts_dir / "p1.json"
    payload = json.loads(draft_file.read_text(encoding="utf-8"))
    payload["status"] = "verified"
    draft_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    res_verified = compile_verified_labels(drafts_dir, gold_path, require_verified_status=True)
    assert res_verified["compiled"] == 1
    assert len(read_jsonl(gold_path)) == 1


def test_lora_target_selection_and_loss_masking():
    modules = [
        "visual.blocks.0.attn.qkv",
        "visual.blocks.0.mlp.fc1",
        "visual.merger.mlp.0",
        "visual.merger.mlp.2",
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.mlp.down_proj",
        "lm_head",
    ]
    selected = select_lora_target_modules(
        modules,
        llm_suffixes=["q_proj", "v_proj", "down_proj"],
        include_vision_projector=True,
    )
    assert selected == [
        "model.layers.0.mlp.down_proj",
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.v_proj",
        "visual.merger.mlp.0",
        "visual.merger.mlp.2",
    ]

    # Right-padded sequence
    labels_right = mask_prompt_labels(
        [10, 11, 99, 12, 20, 21, 0, 0],
        prompt_length=4,
        pad_token_id=0,
        ignored_token_ids={99},
        attention_mask=[1, 1, 1, 1, 1, 1, 0, 0],
    )
    assert labels_right == [-100, -100, -100, -100, 20, 21, -100, -100]

    # Left-padded sequence (2 leading pads + 4 prompt tokens + 2 assistant tokens)
    labels_left = mask_prompt_labels(
        [0, 0, 10, 11, 99, 12, 20, 21],
        prompt_length=4,
        pad_token_id=0,
        ignored_token_ids={99},
        attention_mask=[0, 0, 1, 1, 1, 1, 1, 1],
    )
    assert labels_left == [-100, -100, -100, -100, -100, -100, 20, 21]

    img = Image.new("RGB", (200, 300), color=(240, 240, 240))
    aug = augment_bill_image(img, random.Random(7))
    assert aug.size == img.size
    assert aug.mode == "RGB"


def test_configs_notebook_and_cli_scripts(tmp_path: Path):
    zero_cfg = InferenceConfig.from_json(REPO_ROOT / "configs" / "zero_shot_qwen25_vl_7b.json")
    lora_cfg = LoraTrainConfig.from_json(REPO_ROOT / "configs" / "lora_qwen25_vl_7b.json")
    assert zero_cfg.model_id == "Qwen/Qwen2.5-VL-7B-Instruct"
    assert lora_cfg.include_vision_projector is True

    nb = json.loads((REPO_ROOT / "notebooks" / "colab_runner.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6
    for cell in code_cells:
        ast.parse("".join(cell["source"]))

    # End-to-end CLI smoke test: audit -> prepare_dataset -> evaluate_predictions
    raw_dir = tmp_path / "raw_img"
    raw_dir.mkdir()
    for i in range(5):
        _make_jpg(raw_dir / f"b{i}.jpg", (1400, 1800), (240, 240, 240))

    manifest = tmp_path / "manifest.jsonl"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "audit_images.py"),
            "--raw-dir",
            str(raw_dir),
            "--output",
            str(manifest),
        ],
        check=True,
    )
    rows = read_jsonl(manifest)
    assert len(rows) == 5

    gold_jsonl = tmp_path / "gold.jsonl"
    preds_jsonl = tmp_path / "preds.jsonl"
    gold_recs = []
    pred_recs = []
    for r in rows:
        bill = BillExtraction(
            lines=[BillLine(sno=1, qty=10, description="Doms Pencil", rate=5.0, amount=50.0)],
            written_total=50.0,
        ).model_dump(mode="json")
        gold_recs.append({"page_id": r["page_id"], "image_path": r["image_path"], "bill": bill})
        pred_recs.append({"page_id": r["page_id"], "image_path": r["image_path"], "parsed": bill, "parse_error": None})
    write_jsonl(gold_jsonl, gold_recs)
    write_jsonl(preds_jsonl, pred_recs)

    splits_dir = tmp_path / "splits"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "prepare_dataset.py"),
            "--gold",
            str(gold_jsonl),
            "--output-dir",
            str(splits_dir),
            "--test-count",
            "1",
            "--val-count",
            "1",
        ],
        check=True,
    )
    assert len(read_jsonl(splits_dir / "train.jsonl")) == 3
    assert len(read_jsonl(splits_dir / "val.jsonl")) == 1
    assert len(read_jsonl(splits_dir / "test.jsonl")) == 1

    metrics_out = tmp_path / "metrics.json"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "evaluate_predictions.py"),
            "--gold",
            str(splits_dir / "test_records.jsonl"),
            "--predictions",
            str(preds_jsonl),
            "--output-json",
            str(metrics_out),
        ],
        check=True,
    )
    metrics = json.loads(metrics_out.read_text(encoding="utf-8"))
    assert metrics["page_perfect_numeric_rate"] == 1.0
