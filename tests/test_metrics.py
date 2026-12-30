from mnemon_ocr.metrics import align_lines, evaluate_page, summarize_evaluations
from mnemon_ocr.schema import BillExtraction, BillLine


def _sample_gold() -> BillExtraction:
    return BillExtraction(
        lines=[
            BillLine(sno=1, qty=100, description="डोम्स पेंसिल 5/-", rate=4.1, amount=410.0),
            BillLine(sno=2, qty=200, description="नटराज रबर", rate=2.4, amount=480.0),
            BillLine(sno=3, qty=50, description="कॉपी शिवालाल 25/-", rate=15.6, amount=780.0),
        ],
        written_total=1670.0,
    )


def test_perfect_prediction_scores_one():
    gold = _sample_gold()
    res = evaluate_page("p1", gold, gold)
    assert res.json_valid is True
    assert res.row_count_exact is True
    assert res.all_numbers_exact_rows == 3
    assert res.written_total_exact is True
    assert res.page_perfect_numeric is True
    assert res.desc_edit_distance == 0

    summary = summarize_evaluations([res])
    assert summary["page_perfect_numeric_rate"] == 1.0
    assert summary["row_f1"] == 1.0
    assert summary["description_cer"] == 0.0


def test_alignment_handles_dropped_middle_row_without_cascading():
    gold = _sample_gold()
    pred = BillExtraction(
        lines=[
            BillLine(sno=1, qty=100, description="डोम्स पेंसिल 5/-", rate=4.1, amount=410.0),
            BillLine(sno=3, qty=50, description="कॉपी शिवालाल 25/-", rate=15.6, amount=780.0),
        ],
        written_total=1670.0,
    )
    aligned = align_lines(gold.active_lines(), pred.active_lines())
    assert len(aligned) == 3
    assert aligned[0][0] is not None and aligned[0][1] is not None
    assert aligned[1][0] is not None and aligned[1][1] is None
    assert aligned[2][0] is not None and aligned[2][1] is not None

    res = evaluate_page("p2", gold, pred)
    assert res.matched_rows == 2
    assert res.all_numbers_exact_rows == 2
    assert res.row_count_exact is False
    assert res.page_perfect_numeric is False

    summary = summarize_evaluations([res])
    assert summary["row_precision"] == 1.0
    assert round(summary["row_recall"], 4) == round(2 / 3, 4)
    # Dropping a row must lower strict numeric exact rate (2/3, not 2/2).
    assert round(summary["all_row_numbers_exact_rate"], 4) == round(2 / 3, 4)


def test_invalid_prediction_counts_against_totals():
    gold = _sample_gold()
    res_ok = evaluate_page("p1", gold, gold)
    res_bad = evaluate_page("p2", gold, None, parse_error="Invalid JSON")
    summary = summarize_evaluations([res_ok, res_bad])
    assert summary["pages"] == 2
    assert summary["json_valid_rate"] == 0.5
    assert summary["page_perfect_numeric_rate"] == 0.5
