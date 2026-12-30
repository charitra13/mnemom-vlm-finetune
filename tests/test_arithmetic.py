from mnemon_ocr.arithmetic import check_bill_arithmetic
from mnemon_ocr.schema import BillExtraction, BillLine, OtherAmount


def test_valid_bill_with_paise_rounding_tolerance():
    bill = BillExtraction(
        lines=[
            BillLine(sno=1, qty=3, description="Box Copy", rate=333.33, amount=1000.0),
            BillLine(sno=2, qty=100, description="Doms Pencil 5/-", rate=4.1, amount=410.0),
            BillLine(sno=3, qty=50, description="Wrong Row", rate=10.0, amount=500.0, crossed_out=True),
        ],
        written_total=1410.0,
    )
    report = check_bill_arithmetic(bill)
    assert report.ok is True
    assert report.needs_review is False
    assert report.active_line_count == 2
    assert report.computed_sum == 1410.0
    assert report.total_ok is True


def test_detects_line_and_total_mismatch():
    bill = BillExtraction(
        lines=[
            BillLine(sno=1, qty=100, description="Doms Pen", rate=3.8, amount=420.0),
        ],
        written_total=500.0,
    )
    report = check_bill_arithmetic(bill)
    assert report.ok is False
    assert report.needs_review is True
    assert any(i.kind == "line_math_mismatch" for i in report.line_issues)
    assert report.total_ok is False
    assert report.total_diff == 80.0


def test_reconciles_packing_charge_in_other_amounts():
    bill = BillExtraction(
        lines=[
            BillLine(sno=1, qty=200, description="Copy Shivalal 25/-", rate=15.65, amount=3130.0),
        ],
        other_amounts=[OtherAmount(label="packing", amount=80.0)],
        written_total=3210.0,
    )
    report = check_bill_arithmetic(bill)
    assert report.total_ok is False
    assert report.total_matches_with_charges is True
    assert report.ok is True


def test_flags_unclear_and_missing_figures_for_review():
    bill = BillExtraction(
        lines=[
            BillLine(sno=1, qty=50, description="Natraj Eraser", rate=None, amount=None, unclear=True),
        ],
        written_total=None,
    )
    report = check_bill_arithmetic(bill)
    assert report.needs_review is True
    kinds = {i.kind for i in report.line_issues}
    assert "unclear" in kinds
    assert "missing_figure" in kinds
