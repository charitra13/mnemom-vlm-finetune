# mnemom-vlm-finetune

Fine-tuning and evaluation pipeline for reading handwritten wholesale stationery bills into structured rows compatible with Mnemon.

## Core Features

- **Bill OCR schema & prompt contract:** Extracts literal handwritten descriptions (Hindi/Devanagari, English, Hinglish, printed MRP) alongside normalized `qty`, `rate`, `amount`, and `written_total` without guessing catalog SKUs.
- **Deterministic arithmetic validation:** Flags line mismatches (`qty * rate != amount`) and bill total discrepancies within Mnemon's ₹0.50 rounding tolerance.
- **Image audit & page-level splitting:** EXIF-aware inspection of `raw_img/` and leak-free train/val/test splits by full page.
- **Human-in-the-loop pre-labeling:** Exports zero-shot predictions with arithmetic flags for fast verification.
- **Zero-shot benchmarking & LoRA fine-tuning:** Supports Qwen2.5-VL / Qwen3-VL on Colab Pro GPUs (L4 / A100), adapting both language layers and the vision-to-language projector with assistant-only loss masking.
- **Dual execution:** Run from your local machine via `google-colab-cli` (`colab new` / `colab exec`) or from Google Colab using `notebooks/colab_runner.ipynb`.

## Setup

### Local (CPU — validation, dataset prep, offline evaluation, tests)

```bash
uv sync --extra dev
uv run pytest
```

### Google Colab Pro (GPU — zero-shot baseline & LoRA training)

1. Mount Google Drive containing `raw_img/`.
2. Clone this repo and install with GPU extras:

```bash
git clone -b development https://github.com/charitra13/mnemom-vlm-finetune.git
cd mnemom-vlm-finetune
pip install -e ".[train]"
```

Or open `notebooks/colab_runner.ipynb` in Google Colab, or drive a Colab VM from your terminal:

```powershell
colab new -s ocr-poc --gpu L4
colab drivemount -s ocr-poc
```

## Usage

1. **Audit raw images and build a manifest:**
   ```bash
   python scripts/audit_images.py \
     --raw-dir /content/drive/MyDrive/<folder>/raw_img \
     --output /content/drive/MyDrive/<folder>/work/manifest.jsonl
   ```
2. **Run zero-shot baseline (or pre-label a batch for review):**
   ```bash
   python scripts/run_benchmark.py \
     --config configs/zero_shot_qwen25_vl_7b.json \
     --input /content/drive/MyDrive/<folder>/work/manifest.jsonl \
     --output-dir /content/drive/MyDrive/<folder>/work/zero_shot
   ```
3. **Prepare page-level train/val/test splits from verified gold labels:**
   ```bash
   python scripts/prepare_dataset.py \
     --gold /content/drive/MyDrive/<folder>/work/gold_labels.jsonl \
     --output-dir /content/drive/MyDrive/<folder>/work/splits
   ```
4. **Fine-tune a LoRA adapter on Colab GPU:**
   ```bash
   python -m mnemon_ocr.train_lora \
     --config configs/lora_qwen25_vl_7b.json \
     --train-file /content/drive/MyDrive/<folder>/work/splits/train.jsonl \
     --val-file /content/drive/MyDrive/<folder>/work/splits/val.jsonl \
     --output-dir /content/drive/MyDrive/<folder>/runs/qwen25_vl_7b_lora_v1
   ```
5. **Evaluate predictions offline (zero GPU needed):**
   ```bash
   python scripts/evaluate_predictions.py \
     --gold /content/drive/MyDrive/<folder>/work/splits/test_records.jsonl \
     --predictions /content/drive/MyDrive/<folder>/runs/eval/predictions.jsonl
   ```
