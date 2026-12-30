"""Deterministic arithmetic validation matching Mnemon's billing tolerance."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .schema import BillExtraction, BillLine

# Handwritten bills round paise (e.g. 3 * 333.33 written as 1000).
MONEY_TOLERANCE = 0.50

_CHARGE_HINTS = ("pack", "deliver", "freight", "post", "charge", "पैकिंग", "भाड़ा", "भाडा")


def amounts_agree(a: float | None, b: float | None, tolerance: float = MONEY_TOLERANCE) -> bool:
    if a is None or b is None:
        return False
    return abs(a - b) <= tolerance + 1e-9


@dataclass(frozen=True)
class LineIssue:
    line_index: int
    sno: int | None
    kind: str
    message: str
    expected_amount: float | None = None
    actual_amount: float | None = None


@dataclass(frozen=True)
class ArithmeticReport:
    ok: bool
    needs_review: bool
    active_line_count: int
    computed_sum: float
    written_total: float | None
    total_ok: bool | None
    total_diff: float | None
    total_matches_with_charges: bool
    line_issues: list[LineIssue] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _line_effective_amount(line: BillLine) -> float | None:
    if line.amount is not None:
        return line.amount
    if line.qty is not None and line.rate is not None:
        return round(line.qty * line.rate, 2)
    return None


def check_bill_arithmetic(
    bill: BillExtraction,
    *,
    tolerance: float = MONEY_TOLERANCE,
) -> ArithmeticReport:
    """Validate row arithmetic (qty * rate ~= amount) and bill total agreement."""
    issues: list[LineIssue] = []
    active = bill.active_lines()
    computed_sum = 0.0

    for idx, line in enumerate(active):
        if line.unclear:
            issues.append(
                LineIssue(
                    line_index=idx,
                    sno=line.sno,
                    kind="unclear",
                    message="Row marked unclear by OCR",
                )
            )
        if not line.description:
            issues.append(
                LineIssue(
                    line_index=idx,
                    sno=line.sno,
                    kind="missing_description",
                    message="Row is missing an item description",
                )
            )

        missing = [
            name
            for name, val in (("qty", line.qty), ("rate", line.rate), ("amount", line.amount))
            if val is None
        ]
        if missing:
            issues.append(
                LineIssue(
                    line_index=idx,
                    sno=line.sno,
                    kind="missing_figure",
                    message=f"Row missing {', '.join(missing)}",
                )
            )

        if line.qty is not None and line.rate is not None and line.amount is not None:
            expected = round(line.qty * line.rate, 2)
            if not amounts_agree(expected, line.amount, tolerance=tolerance):
                issues.append(
                    LineIssue(
                        line_index=idx,
                        sno=line.sno,
                        kind="line_math_mismatch",
                        message=(
                            f"qty ({line.qty}) * rate ({line.rate}) = {expected:.2f}, "
                            f"but written amount is {line.amount:.2f}"
                        ),
                        expected_amount=expected,
                        actual_amount=line.amount,
                    )
                )

        eff = _line_effective_amount(line)
        if eff is not None:
            computed_sum = round(computed_sum + eff, 2)

    total_ok: bool | None = None
    total_diff: float | None = None
    total_matches_with_charges = False

    if bill.written_total is not None:
        total_diff = round(bill.written_total - computed_sum, 2)
        total_ok = amounts_agree(computed_sum, bill.written_total, tolerance=tolerance)
        if not total_ok and bill.other_amounts:
            charges = sum(
                oa.amount
                for oa in bill.other_amounts
                if oa.amount is not None
                and any(hint in oa.label.lower() for hint in _CHARGE_HINTS)
            )
            if charges > 0:
                total_matches_with_charges = amounts_agree(
                    round(computed_sum + charges, 2),
                    bill.written_total,
                    tolerance=tolerance,
                )

    has_math_error = any(i.kind == "line_math_mismatch" for i in issues)
    total_failed = total_ok is False and not total_matches_with_charges
    ok = not has_math_error and not total_failed
    needs_review = bool(issues) or total_failed or len(active) == 0

    return ArithmeticReport(
        ok=ok,
        needs_review=needs_review,
        active_line_count=len(active),
        computed_sum=computed_sum,
        written_total=bill.written_total,
        total_ok=total_ok,
        total_diff=total_diff,
        total_matches_with_charges=total_matches_with_charges,
        line_issues=issues,
    )
