"""Page text as it appears in the PDF and Excel reports."""
import io

import pandas as pd
from openpyxl import load_workbook

from caplife.monitor_report import _markup
from caplife.train_report import TrainView, xlsx_bytes


def test_pdf_markup_keeps_bold_and_line_breaks_and_escapes_the_rest():
    assert _markup("**Forecasts withheld.** Did not pass:\n• a < b") == \
        "<b>Forecasts withheld.</b> Did not pass:<br/>• a &lt; b"


def test_train_workbook_shows_whole_hours_and_plain_text():
    test = pd.DataFrame({"Capacitor": ["A"], "Predicted failure age (h)": [1384.28], "Result": ["Inside range"]})
    models = pd.DataFrame({"Model": ["Neural network"], "Failures inside 80% range": [0.875]})
    view = TrainView(
        source="bench", data_metrics=[("Capacitors measured", "1")], split="Split", tags=[], data_note="",
        excluded={}, model_table=models, test_legend="", test_chart=None, test_table=test, passed=False,
        verdict="**Not passed.** The neural network did not pass:", reasons=["Too few failures."],
        checks="Checks: at least 3 observed test failures.", warnings=[], unused_note=None, tables={"Model comparison": models, "Test results": test})
    book = load_workbook(io.BytesIO(xlsx_bytes(view)))
    overview = dict(row for row in book["Overview"].iter_rows(values_only=True) if row[0])
    assert overview["Verdict"] == "Not passed. The neural network did not pass:"
    assert overview["Reason"] == "Too few failures."
    assert overview["Checks"] == "at least 3 observed test failures."
    age = book["Test results"]["B2"]
    assert age.value == 1384.28 and age.number_format == "#,##0"  # full value, shown as whole hours
    assert book["Model comparison"]["B2"].number_format == "0%"


def test_pdf_columns_are_wide_enough_for_their_longest_word():
    from reportlab.pdfbase.pdfmetrics import stringWidth
    from caplife.monitor_report import _column_widths
    headers = ["Capacitor", "Parameters", "Remaining Life, 80% Range (h)", "Ambient Temperature (°C)", "Rated Temperature (°C)", "Applied Ripple (A)"]
    widths = _column_widths([headers, ["C01", "6 of 6", "1,537 – 2,210", "111", "105", "1.951"]], [1, 1, 1.5, 1, 1, 1],
                            500, "Helvetica", 7.2)
    assert abs(sum(widths) - 500) < 1e-6
    for header, w in zip(headers, widths):
        assert w >= max(stringWidth(word, "Helvetica", 7.2) for word in header.split())


def test_failure_on_the_shown_edge_of_the_range_is_inside():
    from caplife.six_rul_page import _failure_check
    last = pd.Series({"End_of_life_reached": False, "Hours": 1000.0, "RUL_low_h": 99.6, "RUL_high_h": 300.4})
    assert _failure_check(1099.8, last) == "Inside"      # shown as 1,100 – 1,300; failed at 1,100
    assert _failure_check(1300.3, last) == "Inside"
    assert _failure_check(1098.0, last) == "Outside: 2 h before"
    assert _failure_check(1302.0, last) == "Outside: 2 h after"
