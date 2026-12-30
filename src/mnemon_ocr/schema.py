"""Structured schema, prompts, and strict JSON parsing for handwritten bills."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

SYSTEM_PROMPT = (
    "You transcribe handwritten Indian wholesale stationery bills into strict JSON. "
    "Read the columns left to right: S.No, quantity (संख्या), item description (विवरण), "
    "rate (दर), and amount (धनराशि). "
    "Preserve the exact handwritten item description in Devanagari, English, or mixed Hinglish "
    "including printed MRP markers like '5/-' or '25/-' when written inside the description. "
    "Do not invent catalog SKU names. "
    "Convert Indian handwritten money notation to decimal numbers: '4/10' -> 4.1, "
    "'2812-50' -> 2812.5, '90/-' or '3130-' -> 90 or 3130. "
    "Keep running subtotals, carried balances, or packing/freight charges in other_amounts, not lines. "
    "Mark scratched-out rows with crossed_out=true. If any figure or text is genuinely illegible, "
    "set it to null and set unclear=true instead of guessing. "
    "Return ONLY valid JSON matching the schema, with no extra text or markdown."
)

USER_PROMPT = (
    "Transcribe this handwritten bill page into JSON with keys: "
    "customer_name, invoice_no, invoice_date (YYYY-MM-DD or null), raw_date, "
    "lines (list of {sno, qty, unit, description, rate, amount, crossed_out, unclear}), "
    "other_amounts (list of {label, amount}), written_total."
)

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_MONEY_RE = re.compile(r"^(\d+)(?:([/=.-])(\d{1,2}))?$")
_DATE_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def to_ascii_digits(text: str) -> str:
    return unicodedata.normalize("NFC", text).translate(_DEVANAGARI_DIGITS)


def parse_money_value(value: Any) -> float | None:
    """Normalize numeric or Indian handwritten money tokens into rounded float rupees.

    Examples:
        "4/10" -> 4.1
        "2812-50" -> 2812.5
        "90/-" -> 90.0
        "3130-" -> 3130.0
        "1,250.50" -> 1250.5
        "" or None -> None
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if not math.isfinite(value) or value < 0:
            return None
        return round(float(value), 2)
    if not isinstance(value, str):
        return None

    raw = to_ascii_digits(value).strip()
    if not raw or raw.lower() in {"null", "none", "n/a", "-", "--", "="}:
        return None
    if re.match(r"^-\d", raw):
        return None

    cleaned = raw.replace("₹", "").replace("Rs.", "").replace("Rs", "").replace("rs.", "").replace("rs", "")
    cleaned = cleaned.replace(",", "").strip()
    cleaned = re.sub(r"^[—–=~(]+", "", cleaned)
    cleaned = re.sub(r"(?:/-|[-—–=~,;:)|/]+)$", "", cleaned).strip()
    if not cleaned:
        return None

    m = _MONEY_RE.match(cleaned)
    if not m:
        return None
    whole = int(m.group(1))
    sep = m.group(2)
    frac = m.group(3)
    if frac is None:
        return float(whole)
    if sep == ".":
        paise = float(f"0.{frac}")
    else:
        paise = int(frac.ljust(2, "0")) / 100.0
    return round(whole + paise, 2)


def parse_qty_value(value: Any) -> float | None:
    """Normalize quantity values; returns None for empty/negative/invalid tokens."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if not math.isfinite(value) or value <= 0:
            return None
        return int(value) if float(value).is_integer() else round(float(value), 3)
    if not isinstance(value, str):
        return None

    raw = to_ascii_digits(value).strip().strip("()")
    raw = raw.replace(",", "").rstrip("-=.,")
    if not raw or raw.lower() in {"null", "none", "n/a"}:
        return None
    if not re.match(r"^\d+(?:\.\d+)?$", raw):
        return None
    num = float(raw)
    if not math.isfinite(num) or num <= 0:
        return None
    return int(num) if num.is_integer() else round(num, 3)


def _clean_opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = unicodedata.normalize("NFC", str(value)).strip()
    return text or None


class BillLine(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sno: int | None = None
    qty: float | None = None
    unit: str | None = None
    description: str = ""
    rate: float | None = None
    amount: float | None = None
    crossed_out: bool = False
    unclear: bool = False

    @field_validator("sno", mode="before")
    @classmethod
    def _coerce_sno(cls, v: Any) -> int | None:
        if v is None or isinstance(v, bool):
            return None
        if isinstance(v, int):
            return v if v > 0 else None
        raw = to_ascii_digits(str(v)).strip().strip("().-")
        return int(raw) if raw.isdigit() and int(raw) > 0 else None

    @field_validator("qty", mode="before")
    @classmethod
    def _coerce_qty(cls, v: Any) -> float | None:
        return parse_qty_value(v)

    @field_validator("unit", mode="before")
    @classmethod
    def _coerce_unit(cls, v: Any) -> str | None:
        return _clean_opt_str(v)

    @field_validator("description", mode="before")
    @classmethod
    def _coerce_description(cls, v: Any) -> str:
        if v is None:
            return ""
        return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(v))).strip()

    @field_validator("rate", "amount", mode="before")
    @classmethod
    def _coerce_money(cls, v: Any) -> float | None:
        return parse_money_value(v)


class OtherAmount(BaseModel):
    model_config = ConfigDict(extra="ignore")

    label: str = ""
    amount: float | None = None

    @field_validator("label", mode="before")
    @classmethod
    def _coerce_label(cls, v: Any) -> str:
        if v is None:
            return ""
        return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(v))).strip()

    @field_validator("amount", mode="before")
    @classmethod
    def _coerce_amount(cls, v: Any) -> float | None:
        return parse_money_value(v)


class BillExtraction(BaseModel):
    model_config = ConfigDict(extra="ignore")

    customer_name: str | None = None
    invoice_no: str | None = None
    invoice_date: str | None = None
    raw_date: str | None = None
    lines: list[BillLine] = Field(default_factory=list)
    other_amounts: list[OtherAmount] = Field(default_factory=list)
    written_total: float | None = None

    @field_validator("customer_name", "invoice_no", "raw_date", mode="before")
    @classmethod
    def _coerce_opt_str(cls, v: Any) -> str | None:
        return _clean_opt_str(v)

    @field_validator("invoice_date", mode="before")
    @classmethod
    def _coerce_iso_date(cls, v: Any) -> str | None:
        text = _clean_opt_str(v)
        if not text:
            return None
        text = to_ascii_digits(text)
        return text if _DATE_ISO_RE.match(text) else None

    @field_validator("written_total", mode="before")
    @classmethod
    def _coerce_total(cls, v: Any) -> float | None:
        return parse_money_value(v)

    def active_lines(self) -> list[BillLine]:
        return [line for line in self.lines if not line.crossed_out]


def extract_json_object(raw_text: str) -> str | None:
    """Extract the first balanced top-level JSON object from model output."""
    if not raw_text:
        return None
    text = _THINK_RE.sub("", raw_text).strip()

    fence = _FENCE_RE.search(text)
    if fence:
        candidate = fence.group(1).strip()
        if candidate.startswith("{"):
            text = candidate

    start = text.find("{")
    if start < 0:
        return None

    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def parse_bill_json(raw_text: str) -> tuple[BillExtraction | None, str | None]:
    """Parse raw model output into a validated BillExtraction.

    Returns (bill, None) on success or (None, error_message) on failure.
    """
    payload_str = extract_json_object(raw_text)
    if payload_str is None:
        return None, "No JSON object found in model output"
    try:
        data = json.loads(payload_str)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON: {exc}"
    if not isinstance(data, dict):
        return None, "Top-level JSON value must be an object"
    try:
        return BillExtraction.model_validate(data), None
    except Exception as exc:  # pydantic.ValidationError
        return None, f"Schema validation failed: {exc}"


def to_canonical_json(bill: BillExtraction, *, indent: int | None = None) -> str:
    """Serialize a BillExtraction with stable key order and UTF-8 Devanagari preserved."""
    return json.dumps(bill.model_dump(mode="json"), ensure_ascii=False, indent=indent)


def _fmt_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.2f}".rstrip("0").rstrip(".")


def format_mnemon_line(line: BillLine) -> str:
    """Format an extracted BillLine into the typed-entry syntax accepted by Mnemon's lib/line.js."""
    parts: list[str] = []
    if line.qty is not None:
        parts.append(_fmt_number(line.qty))
        if line.unit:
            parts.append(line.unit)
    if line.description:
        parts.append(line.description)
    if line.rate is not None:
        parts.append(f"rate {_fmt_number(line.rate)}")
    return " ".join(parts).strip()
