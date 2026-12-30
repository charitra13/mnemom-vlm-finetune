from mnemon_ocr.schema import (
    BillExtraction,
    BillLine,
    format_mnemon_line,
    parse_bill_json,
    parse_money_value,
    to_canonical_json,
)


def test_parse_money_indian_notations():
    assert parse_money_value("4/10") == 4.1
    assert parse_money_value("37/50") == 37.5
    assert parse_money_value("2812-50") == 2812.5
    assert parse_money_value("90/-") == 90.0
    assert parse_money_value("3130-") == 3130.0
    assert parse_money_value("₹1,250.50") == 1250.5
    assert parse_money_value("४/१०") == 4.1
    assert parse_money_value("0") == 0.0
    assert parse_money_value("") is None
    assert parse_money_value("-") is None
    assert parse_money_value("-50") is None
    assert parse_money_value(None) is None


def test_parse_bill_json_strips_think_and_fences():
    raw = """<think>Reading columns left to right...</think>
```json
{
  "customer_name": "अंकुर स्टोर मडावरा",
  "invoice_no": "205",
  "invoice_date": "2026-10-08",
  "raw_date": "8-10-2026",
  "lines": [
    {
      "sno": "1",
      "qty": "100",
      "unit": "pcs",
      "description": "पेंसिल डोम्स ब्लू 5/-",
      "rate": "4/10",
      "amount": "410 =",
      "crossed_out": false,
      "unclear": false
    }
  ],
  "other_amounts": [],
  "written_total": "410-"
}
```
"""
    bill, err = parse_bill_json(raw)
    assert err is None
    assert bill is not None
    assert bill.customer_name == "अंकुर स्टोर मडावरा"
    assert bill.invoice_no == "205"
    assert bill.invoice_date == "2026-10-08"
    assert len(bill.lines) == 1
    assert bill.lines[0].qty == 100
    assert bill.lines[0].rate == 4.1
    assert bill.lines[0].amount == 410.0
    assert bill.written_total == 410.0

    canonical = to_canonical_json(bill)
    assert "अंकुर स्टोर मडावरा" in canonical
    reparsed, err2 = parse_bill_json(canonical)
    assert err2 is None
    assert reparsed == bill


def test_parse_bill_json_handles_malformed_output():
    bill, err = parse_bill_json("No structured data here")
    assert bill is None
    assert err is not None

    bill2, err2 = parse_bill_json("{not valid json}")
    assert bill2 is None
    assert err2 is not None and "Invalid JSON" in err2


def test_format_mnemon_line():
    line = BillLine(
        sno=1,
        qty=100,
        unit="pcs",
        description="डोम्स रबर 5/-",
        rate=4.1,
        amount=410.0,
    )
    assert format_mnemon_line(line) == "100 pcs डोम्स रबर 5/- rate 4.1"

    minimal = BillLine(description="Natraj 621 Pencil")
    assert format_mnemon_line(minimal) == "Natraj 621 Pencil"


def test_invalid_iso_date_becomes_none_preserving_raw_date():
    bill = BillExtraction.model_validate(
        {"invoice_date": "8-10-2026", "raw_date": "8-10-2026", "lines": []}
    )
    assert bill.invoice_date is None
    assert bill.raw_date == "8-10-2026"
