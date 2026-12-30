"""PoC evaluation metrics for handwritten bill extraction."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass

from .arithmetic import check_bill_arithmetic
from .schema import BillExtraction, BillLine

NUMERIC_EPS = 0.005


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).strip().lower()


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def char_similarity(a: str, b: str) -> float:
    na, nb = _norm_text(a), _norm_text(b)
    if not na and not nb:
        return 1.0
    denom = max(len(na), len(nb))
    return max(0.0, 1.0 - levenshtein(na, nb) / denom)


def numbers_exact(a: float | None, b: float | None, eps: float = NUMERIC_EPS) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return abs(a - b) <= eps


def _line_pair_score(gold: BillLine, pred: BillLine) -> float:
    """Order-preserving alignment affinity in [0, 1]."""
    score = 0.0
    score += 0.45 * char_similarity(gold.description, pred.description)
    score += 0.15 if numbers_exact(gold.qty, pred.qty) else 0.0
    score += 0.20 if numbers_exact(gold.rate, pred.rate) else 0.0
    score += 0.20 if numbers_exact(gold.amount, pred.amount) else 0.0
    return score


def align_lines(
    gold_lines: list[BillLine],
    pred_lines: list[BillLine],
    *,
    min_pair_score: float = 0.25,
) -> list[tuple[BillLine | None, BillLine | None]]:
    """Align active bill lines in reading order via DP so one missed row doesn't shift all others."""
    n, m = len(gold_lines), len(pred_lines)
    gap_penalty = -0.15
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    back: list[list[str]] = [[""] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i * gap_penalty
        back[i][0] = "U"
    for j in range(1, m + 1):
        dp[0][j] = j * gap_penalty
        back[0][j] = "L"

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            pair = _line_pair_score(gold_lines[i - 1], pred_lines[j - 1])
            diag_val = dp[i - 1][j - 1] + (pair if pair >= min_pair_score else -1.0)
            up_val = dp[i - 1][j] + gap_penalty
            left_val = dp[i][j - 1] + gap_penalty
            best = max(diag_val, up_val, left_val)
            dp[i][j] = best
            if best == diag_val:
                back[i][j] = "D"
            elif best == up_val:
                back[i][j] = "U"
            else:
                back[i][j] = "L"

    aligned: list[tuple[BillLine | None, BillLine | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        move = back[i][j]
        if move == "D":
            aligned.append((gold_lines[i - 1], pred_lines[j - 1]))
            i -= 1
            j -= 1
        elif move == "U":
            aligned.append((gold_lines[i - 1], None))
            i -= 1
        else:
            aligned.append((None, pred_lines[j - 1]))
            j -= 1
    aligned.reverse()
    return aligned


@dataclass(frozen=True)
class PageEval:
    page_id: str
    json_valid: bool
    parse_error: str | None
    gold_rows: int
    pred_rows: int
    matched_rows: int
    row_count_exact: bool
    qty_exact: int
    rate_exact: int
    amount_exact: int
    all_numbers_exact_rows: int
    total_row_slots: int
    written_total_exact: bool
    page_perfect_numeric: bool
    desc_edit_distance: int
    desc_gold_chars: int
    arithmetic_ok: bool

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_page(
    page_id: str,
    gold: BillExtraction,
    pred: BillExtraction | None,
    *,
    parse_error: str | None = None,
) -> PageEval:
    gold_lines = gold.active_lines()
    if pred is None:
        gold_chars = sum(len(_norm_text(line.description)) for line in gold_lines)
        return PageEval(
            page_id=page_id,
            json_valid=False,
            parse_error=parse_error or "Missing prediction",
            gold_rows=len(gold_lines),
            pred_rows=0,
            matched_rows=0,
            row_count_exact=len(gold_lines) == 0,
            qty_exact=0,
            rate_exact=0,
            amount_exact=0,
            all_numbers_exact_rows=0,
            total_row_slots=len(gold_lines),
            written_total_exact=False,
            page_perfect_numeric=False,
            desc_edit_distance=gold_chars,
            desc_gold_chars=gold_chars,
            arithmetic_ok=False,
        )

    pred_lines = pred.active_lines()
    aligned = align_lines(gold_lines, pred_lines)

    matched = 0
    qty_ok = 0
    rate_ok = 0
    amount_ok = 0
    all_num_ok = 0
    edit_sum = 0
    gold_chars = 0

    for g_line, p_line in aligned:
        g_desc = _norm_text(g_line.description) if g_line else ""
        p_desc = _norm_text(p_line.description) if p_line else ""
        gold_chars += len(g_desc)
        edit_sum += levenshtein(g_desc, p_desc)

        if g_line is not None and p_line is not None:
            matched += 1
            q = numbers_exact(g_line.qty, p_line.qty)
            r = numbers_exact(g_line.rate, p_line.rate)
            a = numbers_exact(g_line.amount, p_line.amount)
            qty_ok += int(q)
            rate_ok += int(r)
            amount_ok += int(a)
            all_num_ok += int(q and r and a)

    slots = len(aligned)
    row_count_exact = len(gold_lines) == len(pred_lines)
    total_exact = numbers_exact(gold.written_total, pred.written_total)
    page_perfect = row_count_exact and all_num_ok == len(gold_lines) and total_exact
    arith = check_bill_arithmetic(pred)

    return PageEval(
        page_id=page_id,
        json_valid=True,
        parse_error=None,
        gold_rows=len(gold_lines),
        pred_rows=len(pred_lines),
        matched_rows=matched,
        row_count_exact=row_count_exact,
        qty_exact=qty_ok,
        rate_exact=rate_ok,
        amount_exact=amount_ok,
        all_numbers_exact_rows=all_num_ok,
        total_row_slots=slots,
        written_total_exact=total_exact,
        page_perfect_numeric=page_perfect,
        desc_edit_distance=edit_sum,
        desc_gold_chars=gold_chars,
        arithmetic_ok=arith.ok,
    )


def summarize_evaluations(pages: list[PageEval]) -> dict[str, float | int]:
    """Aggregate per-page evaluations into PoC go/no-go summary metrics."""
    n = len(pages)
    if n == 0:
        return {"pages": 0}

    total_gold_rows = sum(p.gold_rows for p in pages)
    total_pred_rows = sum(p.pred_rows for p in pages)
    total_matched = sum(p.matched_rows for p in pages)
    total_slots = sum(p.total_row_slots for p in pages)
    total_gold_chars = sum(p.desc_gold_chars for p in pages)
    total_edits = sum(p.desc_edit_distance for p in pages)

    row_precision = total_matched / total_pred_rows if total_pred_rows else 0.0
    row_recall = total_matched / total_gold_rows if total_gold_rows else 0.0
    row_f1 = (
        2 * row_precision * row_recall / (row_precision + row_recall)
        if (row_precision + row_recall)
        else 0.0
    )

    def _ratio(num: int, den: int) -> float:
        return round(num / den, 4) if den else 0.0

    return {
        "pages": n,
        "json_valid_rate": _ratio(sum(int(p.json_valid) for p in pages), n),
        "row_count_exact_rate": _ratio(sum(int(p.row_count_exact) for p in pages), n),
        "row_precision": round(row_precision, 4),
        "row_recall": round(row_recall, 4),
        "row_f1": round(row_f1, 4),
        "qty_exact_rate": _ratio(sum(p.qty_exact for p in pages), total_slots),
        "rate_exact_rate": _ratio(sum(p.rate_exact for p in pages), total_slots),
        "amount_exact_rate": _ratio(sum(p.amount_exact for p in pages), total_slots),
        "all_row_numbers_exact_rate": _ratio(
            sum(p.all_numbers_exact_rows for p in pages), total_slots
        ),
        "written_total_exact_rate": _ratio(sum(int(p.written_total_exact) for p in pages), n),
        "page_perfect_numeric_rate": _ratio(sum(int(p.page_perfect_numeric) for p in pages), n),
        "description_cer": _ratio(total_edits, total_gold_chars),
        "arithmetic_pass_rate": _ratio(sum(int(p.arithmetic_ok) for p in pages), n),
        "gold_rows": total_gold_rows,
        "pred_rows": total_pred_rows,
        "matched_rows": total_matched,
    }
