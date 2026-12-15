import pandas as pd
import json
"""Open every workspace of the Streamlit app headlessly and exercise its main actions."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
MAIN_KEY = "caplife_workflow_v07"
MONITOR = "Six-parameter RUL prediction (demonstration model)"
TRAIN = "Train an RUL model on uploaded outcomes"
MY_DATA = "My saved datasets"

# Shown label -> internal workspace value, as defined in app.py; the only three workspaces.
WORKSPACES = {"Monitor and Predict": MONITOR, "Train The AI": TRAIN, "My Data": MY_DATA}

def example_csvs() -> tuple[bytes, bytes]:
    """The simulated Train The AI example (37 capacitors in four experiments) as measurement and outcome files."""
    from caplife.rul_example import example_dataset
    measurements, outcomes = example_dataset()
    return measurements.to_csv(index=False).encode(), outcomes.to_csv(index=False).encode()


def upload_rul_example(app):
    """Train The AI with the simulated example uploaded as its two files."""
    measurements, outcomes = example_csvs()
    uploaders = app.get("file_uploader")
    uploaders[0].upload("example_measurements.csv", measurements, "text/csv")
    uploaders[1].upload("example_outcomes.csv", outcomes, "text/csv")
    app.run()
    return app


def upload_example(app):
    """Monitor and Predict with the twelve simulated example capacitors, uploaded as a file."""
    from caplife.six_rul import example_fleet
    measurements, _ = example_fleet()
    app.get("file_uploader")[0].upload("example.csv", measurements.to_csv(index=False).encode(), "text/csv").run()
    return app



def open_workspace(label: str, timeout: float = 120) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=timeout)
    app.run()
    assert app.sidebar.radio(key=MAIN_KEY).options == list(WORKSPACES)
    assert len(app.sidebar.radio) == 1  # no Research list any more
    app.sidebar.radio(key=MAIN_KEY).set_value(WORKSPACES[label]).run()
    assert not app.exception, app.exception
    return app


def metric(app: AppTest, label: str) -> str:
    return next(m.value for m in app.metric if m.label == label)


@pytest.mark.parametrize("label", list(WORKSPACES))
def test_every_workspace_opens_without_error(label):
    app = open_workspace(label)
    assert app.header[0].value == label


def test_monitor_example_shows_fleet_and_capacitor_detail():
    app = open_workspace("Monitor and Predict")
    upload_example(app)
    assert not app.exception
    assert metric(app, "Capacitors") == "12"  # two simulated capacitors per end-of-life cause
    assert metric(app, "Probable RUL").endswith(" h")
    app.selectbox(key="caplife_six_device").set_value("DEMO_04").run()
    assert not app.exception
    from caplife.six_rul import SixRULModel, example_fleet
    from caplife.six_rul_page import ARTIFACT_DIR
    measurements, _ = example_fleet()
    expected = SixRULModel(ARTIFACT_DIR).assess(measurements.query("Cap_ID == 'DEMO_04'")).iloc[-1]
    assert metric(app, "Overall Remaining Health") == f"{expected['Overall_health_pct']:.0f}%"
    labels = [m.label for m in app.metric]
    assert labels[-5:] == ["Probable RUL", "80% Range Of RUL", "Probable Failure Age", "80% Range of Failure Age",
                           "Overall Remaining Health"]  # the page's last cards: below the remaining-life chart
    age = lambda value: [float(part.rstrip("k")) * (1000 if part.endswith("k") else 1)
                         for part in value.removesuffix("\u00a0h").split("–")]
    low, high = age(metric(app, "80% Range of Failure Age"))
    middle = float(metric(app, "Probable Failure Age").split()[0].replace(",", ""))
    assert low <= middle <= high
    assert not any(e.label.startswith("About the model") for e in app.expander)  # no built-in model card


def test_monitor_pdf_report_is_the_page_as_shown():
    """The PDF follows the page: the limit and condition boxes as shown, and the page's own charts."""
    import io
    import json

    import openpyxl
    from pypdf import PdfReader

    from caplife import operating_conditions as conditions
    from caplife import six_rul_page as page
    from caplife.monitor_report import pdf_bytes, xlsx_bytes
    from caplife.six_rul import example_fleet, full_limits

    app = open_workspace("Monitor and Predict")
    upload_example(app)
    device = app.selectbox(key="caplife_six_device").value
    app.number_input(key=f"caplife_six_limit_{device}_ESR_ohm").set_value(150.0).run()
    recorded = app.number_input(key=f"caplife_six_condition_{device}_Ambient_C").value
    app.number_input(key=f"caplife_six_condition_{device}_Ambient_C").set_value(recorded + 5).run()
    assert not app.exception, app.exception
    view = app.session_state[page.REPORT_VIEW]
    assert ("ESR rise (%)", "150.00", True) in view.limits
    ambient = next(box for box in view.conditions if box[0].startswith("Ambient"))
    assert ambient[1] == f"{recorded + 5:,.2f}" and ambient[2] == f"{recorded:,.2f}"
    assert ("violet", "Changed conditions in use") in view.badges
    titles = [section.title for section in view.sections]
    assert titles == ["Six-parameter history", "Predicted parameter trends to end of life",
                      "Remaining-life prediction over time"]
    assert len(view.sections[0].charts) == 6 and len(view.sections[1].charts) == 6

    measurements, _ = example_fleet()
    limits = {d: full_limits() for d in measurements["Cap_ID"].unique()}
    results = page._assess_cached(measurements, json.dumps(limits, sort_keys=True), json.dumps({}), "test")
    readings, assessment = results[device]
    report = page._report("Simulated example", view.fleet, device, readings, assessment, page._measured(readings),
                          limits[device], limits, conditions.latest(readings), {}, None, measurements, view)
    pdf = pdf_bytes(report)
    assert pdf[:4] == b"%PDF"
    text = " ".join(p.extract_text() for p in PdfReader(io.BytesIO(pdf)).pages)
    for words in ("Fleet overview", f"End-of-life limits for {device}", "ESR rise (%)", "150.00",
                  f"Operating conditions for {device}", f"Recorded: {recorded:,.2f}", "Changed conditions in use",
                  "Six-parameter history", "Predicted parameter trends to end of life",
                  "Remaining-life prediction over time"):
        assert words in text, words
    sheets = openpyxl.load_workbook(io.BytesIO(xlsx_bytes(report)))
    assert {"Overview", "Fleet", f"{device} history", "Limits", "Measurements"} <= set(sheets.sheetnames)
    assert "ESR rise (%)" in [cell.value for cell in sheets["Limits"][1]]


def test_monitor_runs_with_only_three_parameters():
    from caplife import operating_conditions as conditions
    from caplife.six_rul import COMMON_SUBSET, example_fleet
    measurements, _ = example_fleet()
    three = measurements[["Cap_ID", "Hours", *COMMON_SUBSET, *conditions.recorded_columns(measurements)]]
    app = open_workspace("Monitor and Predict")
    assert not app.checkbox  # the example has no "only three parameters" option any more
    app.get("file_uploader")[0].upload("three.csv", three.to_csv(index=False).encode(), "text/csv").run()
    assert not app.exception, app.exception
    assert any("Using 3 of 6 parameters" in c.value for c in app.caption)
    assert not app.info
    assert metric(app, "Probable RUL").endswith(" h")


def test_monitor_takes_user_limits_and_forecasts_parameter_trends():
    app = open_workspace("Monitor and Predict")
    upload_example(app)
    device = app.selectbox(key="caplife_six_device").value
    boxes = [box for box in app.number_input if box.key.startswith(f"caplife_six_limit_{device}_")]
    assert len(boxes) == 6  # the six limits only: the temperature law runs in the background
    assert not any(box.key.endswith(("_ev", "_heating_k")) for box in app.number_input)
    assert any("Predicted parameter trends to end of life" in m.value for m in app.markdown)
    reset = lambda: app.button(key=f"caplife_six_reset_{device}")
    assert reset().disabled  # nothing to reset while every limit is at its default
    before = metric(app, "Overall Remaining Health")
    # A tighter limit must shorten the life; a looser one's effect can be too small to show.
    app.number_input(key=f"caplife_six_limit_{device}_Capacitance_uF").set_value(10.0).run()
    assert not app.exception
    assert metric(app, "Overall Remaining Health") != before
    assert any("Custom limits:" in c.value for c in app.caption)
    assert not reset().disabled
    app.number_input(key=f"caplife_six_limit_{device}_Capacitance_uF").set_value(20.0).run()
    assert reset().disabled  # back at the default by hand: greyed out again
    app.number_input(key=f"caplife_six_limit_{device}_ESR_ohm").set_value(150.0).run()
    reset().click().run()
    assert not app.exception and reset().disabled
    assert app.number_input(key=f"caplife_six_limit_{device}_ESR_ohm").value == 100.0


def test_monitor_overall_health_follows_the_operating_conditions():
    app = open_workspace("Monitor and Predict")
    upload_example(app)
    device = app.selectbox(key="caplife_six_device").value
    ambient = f"caplife_six_condition_{device}_Ambient_C"
    percent = lambda: float(metric(app, "Overall Remaining Health").rstrip("%"))
    life = lambda: metric(app, "Probable RUL")
    start, start_life = percent(), life()
    app.number_input(key=ambient).set_value(60.0).run()
    assert not app.exception, app.exception
    cooler, cooler_life = percent(), life()
    app.number_input(key=ambient).set_value(115.0).run()
    assert not app.exception, app.exception
    hotter = percent()
    # Cooler air: longer remaining life, so more of the capacitor's whole life is still ahead; hotter: less.
    assert cooler > start > hotter and cooler_life != start_life


def test_monitor_warns_when_the_ambient_runs_above_the_rating():
    app = open_workspace("Monitor and Predict")
    upload_example(app)
    device = app.selectbox(key="caplife_six_device").value
    assert not any("rated temperature" in w.value for w in app.warning)
    app.number_input(key=f"caplife_six_condition_{device}_Ambient_C").set_value(125.0).run()
    assert not app.exception, app.exception
    # 2x per 3 °C above the 105 °C rating: 2 ** (20 / 3) = 101.6x at 125 °C.
    ambient = next(w.value for w in app.warning if "Ambient 125 °C is above the 105 °C rated temperature" in w.value)
    assert "outside the part's specification" in ambient and "101.6 times faster" in ambient and "best case" in ambient
    # Ratings come from the datasheet: never editable, and shown in the fleet table, not under the condition boxes.
    keys = {getattr(box, "key", "") for box in app.number_input}
    assert not any(f"_{column}" in key for key in keys for column in ("Rated_Temp_C", "Rated_V", "Rated_Ripple_A",
                                                                         "Rated_Life_h"))
    assert not any(c.value.startswith("Datasheet ratings") for c in app.caption)
    labels = [box.label for box in app.number_input if f"caplife_six_condition_{device}_" in (box.key or "")]
    assert labels == ["Ambient temperature (°C)", "Applied voltage (V)", "Applied ripple (A)", "Operating frequency (Hz)"]
    # The fleet table: each applied value beside its rating, the applied ones as changed; no ratios, no rated life.
    fleet = app.dataframe[0].value
    columns = list(fleet.columns)
    order = ["Ambient Temperature (°C)", "Rated Temperature (°C)", "Applied Voltage (V)", "Rated Voltage (V)",
             "Applied Ripple (A)", "Rated Ripple (A)", "Operating Frequency (Hz)"]
    assert columns[-len(order):] == order
    assert not {"Voltage / Rated", "Ripple / Rated"} & set(columns) and not any("Life" in c for c in columns)
    row = fleet.loc[fleet["Capacitor"].astype(str) == str(device)].iloc[0]
    assert row["Ambient Temperature (°C)"] == 125.0 and row["Rated Temperature (°C)"] == 105.0


def test_monitor_what_if_scales_the_whole_life_by_the_arrhenius_factor():
    """+10 °C ambient below the rating: by the aging law the predicted end-of-life age moves by the Arrhenius factor (as
    if the capacitor had always run there), by the law alone; remaining life is that age less its age, and health
    follows from them."""
    from caplife import arrhenius
    app = open_workspace("Monitor and Predict")
    upload_example(app)
    device = app.selectbox(key="caplife_six_device").value
    ambient = app.number_input(key=f"caplife_six_condition_{device}_Ambient_C")
    hours = lambda name: float(metric(app, name).split()[0].replace(",", ""))
    end_before = hours("Probable Failure Age")
    start = ambient.value
    ambient.set_value(start + 10.0).run()
    assert not app.exception, app.exception
    end_after, life_after = hours("Probable Failure Age"), hours("Probable RUL")
    fleet = app.dataframe[0].value
    row = fleet.loc[fleet["Capacitor"].astype(str) == str(device)].iloc[0]
    assert row["Ambient Temperature (°C)"] == start + 10.0 and row["Rated Temperature (°C)"] == 105.0
    age = row["Latest Reading (h)"]
    # Core = ambient + the same ripple heating, so the factor is Arrhenius between the two core temperatures.
    detail = next(m for m in app.metric if m.label == "Probable RUL").help
    factor = float(detail.split("its whole life is ")[1].split("×")[0])
    assert abs(factor - 0.5) < 0.08  # about 2x per 10 °C
    number = lambda text: float(text.split(" h")[0].replace(",", ""))
    by_law = number(detail.split("moves from ")[1].split(" to ")[1])
    # The example's core temperature varied a little between readings, so its past hours convert at slightly
    # different rates than the latest conditions: close to, not exactly, the factor times the recorded age.
    assert abs(by_law - end_before * factor) <= 0.02 * end_before
    assert abs(end_after - by_law) <= 1  # the explanation gives the card's own number, by the law alone
    assert "datasheet gives" not in detail  # nothing pulls it toward the rated life
    assert abs(life_after - (end_after - age)) <= 1
    health = float(metric(app, "Overall Remaining Health").rstrip("%"))
    assert abs(health - 100 * life_after / end_after) <= 0.5 + 1e-9
    assert arrhenius.LIFE_LIMIT_H[1] > end_after


def test_monitor_what_if_past_end_of_life_shows_when_it_would_have_ended():
    """Far above the rating throughout: a short life, long before the capacitor's present age.
    The end-of-life age is that earlier age, not its present one, and the fleet counts it as at end of life."""
    app = open_workspace("Monitor and Predict")
    upload_example(app)
    device = app.selectbox(key="caplife_six_device").value
    fleet = app.dataframe[0].value
    row = fleet.loc[fleet["Capacitor"].astype(str) == str(device)].iloc[0]
    age = row["Latest Reading (h)"]
    app.number_input(key=f"caplife_six_condition_{device}_Ambient_C").set_value(140.0).run()  # far above the rating
    assert not app.exception, app.exception
    hours = lambda name: float(metric(app, name).split()[0].replace(",", ""))
    assert hours("Probable RUL") == 0 and metric(app, "Overall Remaining Health") == "0%"
    assert metric(app, "80% Range Of RUL") == "0 h"
    end = hours("Probable Failure Age")
    assert end < age
    warning = next(w.value for w in app.warning if "would have reached end of life" in w.value)
    assert f"{end:,.0f} h" in warning and f"{age:,.0f} h" in warning
    fleet = app.dataframe[0].value
    row = fleet.loc[fleet["Capacitor"].astype(str) == str(device)].iloc[0]
    assert row["Status"] == "End of life"
    assert not any("Predicted parameter trends" in m.value for m in app.markdown)  # nothing left to forecast
    # Its gold points say so in their pop-ups: "Already failed" and 0, not "8,760 – 8,760" and "0 – 0".
    from caplife import six_rul_page as page
    chart = app.session_state[page.REPORT_VIEW].sections[-1].charts[0][1].to_dict()
    gold = [row for rows in chart["datasets"].values() for row in rows
            if row.get("point") == "Prediction for Changed Condition"]
    assert gold and all(row["failure"] == page.ALREADY_FAILED and row["range"] == "0" for row in gold)


def test_train_the_ai_example_passes_without_forecasting():
    app = open_workspace("Train The AI")
    upload_rul_example(app)
    app.radio(key="caplife_rul_split_v2").set_value("One test experiment").run()
    app.selectbox(key="caplife_rul_calibration").set_value("SYN_EXP_C").run()
    app.selectbox(key="caplife_rul_test").set_value("SYN_EXP_B").run()
    next(b for b in app.button if b.label == "Train and test the model").click().run()
    assert not app.exception
    assert any("Passed." in s.value for s in app.success)
    assert not any("Remaining-life" in h.value for h in app.subheader)  # training and testing only, no forecasts
    assert any("no outcome row" in c.value for c in app.caption)  # the example's running capacitors are named
    assert not any(e.label == "How it works" for e in app.expander)
    assert any("Parameters 6 of 6" in m.value for m in app.markdown)  # a tag under 1 · Data used
    assert not app.info  # the example's note is in the Data help, not a box
    # The limits that defined failure start at the defaults; the comparison includes the built-in model.
    assert app.number_input(key="caplife_rul_limit_Capacitance_uF").value == 20.0
    assert app.number_input(key="caplife_rul_limit_ESR_ohm").value == 100.0  # shown as % rise
    assert not any(box.key.endswith(("_ev", "_heating_k")) for box in app.number_input)  # temperature in the background
    models = next(d.value for d in app.dataframe if "Model" in d.value)["Model"].tolist()
    assert models == ["Your trained model", "Built-in model", "Average lifetime only"]
    assert any(e.label == "What your data tested" for e in app.expander)
    # A different limit is a different training run, counted as another setting tried.
    app.number_input(key="caplife_rul_limit_Capacitance_uF").set_value(25.0).run()
    next(b for b in app.button if b.label == "Train and test the model").click().run()
    assert not app.exception
    assert any("2 different settings" in w.value for w in app.warning)


def test_my_data_asks_to_sign_in_when_signed_out():
    app = open_workspace("My Data")
    assert any("Sign in" in i.value for i in app.info)


def test_privacy_page_is_served_on_the_app_domain():
    app = AppTest.from_file(APP, default_timeout=60)
    app.query_params["page"] = "privacy"
    app.run()
    assert not app.exception
    assert app.title[0].value == "Privacy policy"
    text = " ".join(m.value for m in app.markdown)
    assert "name**, **email address" in text and "My Data" in text
    assert not app.sidebar.radio  # the policy is a standalone page


def test_app_opens_on_home_and_each_card_opens_its_workspace():
    app = AppTest.from_file(APP, default_timeout=120)
    app.run()
    assert not app.exception
    assert app.sidebar.radio(key=MAIN_KEY).value is None  # no workspace chosen: Home
    assert "Home" not in app.sidebar.radio(key=MAIN_KEY).options
    assert any("Choose where to start" in str(h.proto) for h in app.get("html"))
    cards = {"caplife_home_open_monitor": "Monitor and Predict", "caplife_home_open_train": "Train The AI",
             "caplife_home_open_data": "My Data"}
    assert {b.key for b in app.button if b.key and b.key.startswith("caplife_home_open_")} == set(cards)
    for key, label in cards.items():
        app.sidebar.button(key="caplife_brand_home").click().run()
        app.button(key=key).click().run()
        assert not app.exception
        assert app.sidebar.radio(key=MAIN_KEY).value == WORKSPACES[label]
        assert app.header[0].value == label


def test_brand_returns_home_from_any_page_and_keeps_the_work():
    app = open_workspace("Monitor and Predict")
    upload_example(app)
    app.sidebar.button(key="caplife_brand_home").click().run()
    assert not app.exception
    assert app.sidebar.radio(key=MAIN_KEY).value is None
    assert any("Choose where to start" in str(h.proto) for h in app.get("html"))
    app.sidebar.radio(key=MAIN_KEY).set_value(MONITOR).run()
    assert any("Using **example.csv**" in c.value for c in app.caption)  # the upload, kept


def test_upload_pages_have_no_column_guides_or_file_settings():
    for label in ("Monitor and Predict", "Train The AI"):
        app = open_workspace(label)
        assert not any(e.label in ("Columns and units", "What goes in each file", "File settings: time unit and pressure")
                       for e in app.expander)


def test_each_chart_zooms_on_its_own_and_resets():
    """A drag zooms one chart; a click or tap does not undo it; Reset zoom or a double-click does."""
    from caplife import six_rul_page as page
    app = open_workspace("Monitor and Predict")
    upload_example(app)
    device = app.selectbox(key="caplife_six_device").value
    history = f"caplife_six_zoom_{device}_history_Capacitance_uF"
    rul = f"caplife_six_zoom_{device}_rul"
    # The drag selection keeps one name, "zoom", so the chart stays the same chart (and in full screen) after a zoom.
    drag = lambda start, stop: {"selection": {"zoom": {"Hours": [start, stop]}, "reset": []}}

    def domains(spec):
        found = [spec.get("encoding", {}).get("x", {}).get("scale", {}).get("domain")]
        for layer in spec.get("layer", []):
            found += domains(layer)
        return found

    chart = lambda section, index: app.session_state[page.REPORT_VIEW].sections[section].charts[index][1].to_dict()
    for key, hours in ((history, (1000.0, 5000.0)), (rul, (2000.0, 9000.0))):  # as a drag in the browser
        app.session_state[key] = drag(*hours)
    app.run()
    assert not app.exception, app.exception
    assert [1000.0, 5000.0] in domains(chart(0, 0))        # the zoomed chart
    assert [1000.0, 5000.0] not in domains(chart(0, 1))    # the others keep their range
    assert [2000.0, 9000.0] in domains(chart(2, 0))
    assert {b.key for b in app.button if b.key and b.key.startswith("caplife_six_zoom_")} == \
        {f"{history}_reset", f"{rul}_reset"}
    app.session_state[rul] = {"selection": {"zoom": {}, "reset": []}}  # a click or tap: the zoom stays
    app.run()
    assert [2000.0, 9000.0] in domains(chart(2, 0))
    app.session_state[rul] = drag(3000.0, 6000.0)  # zoom again, inside the zoom
    app.run()
    assert [3000.0, 6000.0] in domains(chart(2, 0))
    app.session_state[rul] = {"selection": {"zoom": {"Hours": [3000.0, 6000.0]}, "reset": [{"Hours": 4500.0}]}}
    app.run()  # a double-click, with the last drag's selection still there
    app.run()
    assert [3000.0, 6000.0] not in domains(chart(2, 0))
    app.session_state[rul] = drag(3000.0, 6000.0)  # the same hours dragged again still zoom
    app.run()
    assert [3000.0, 6000.0] not in domains(chart(2, 0))  # (unchanged selection: no new drag yet)
    app.session_state[rul] = {"selection": {"zoom": {}, "reset": [{"Hours": 4500.0}]}}
    app.run()
    app.session_state[rul] = drag(3000.0, 6000.0)
    app.run()
    assert [3000.0, 6000.0] in domains(chart(2, 0))
    app.button(key=f"{history}_reset").click().run()  # Reset zoom by the title
    assert [1000.0, 5000.0] not in domains(chart(0, 0))


def test_uploaded_file_and_choices_are_kept_when_visiting_other_pages():
    from caplife.six_rul import example_fleet
    app = open_workspace("Monitor and Predict")
    measurements, _ = example_fleet()
    app.get("file_uploader")[0].upload("bench.csv", measurements.to_csv(index=False).encode(), "text/csv").run()
    assert not app.exception, app.exception
    app.selectbox(key="caplife_six_device").set_value("DEMO_04").run()
    app.number_input(key="caplife_six_limit_DEMO_04_Capacitance_uF").set_value(25.0).run()
    for elsewhere in (WORKSPACES["Train The AI"], None, WORKSPACES["My Data"]):  # None is Home
        if elsewhere is None:
            app.sidebar.button(key="caplife_brand_home").click().run()
        else:
            app.sidebar.radio(key=MAIN_KEY).set_value(elsewhere).run()
        app.sidebar.radio(key=MAIN_KEY).set_value(MONITOR).run()
        assert not app.exception, app.exception
        assert any("Using **bench.csv**" in c.value for c in app.caption)  # the upload, kept
        assert app.selectbox(key="caplife_six_device").value == "DEMO_04"
        assert app.number_input(key="caplife_six_limit_DEMO_04_Capacitance_uF").value == 25.0
        assert metric(app, "Capacitors") == "12"
    app.button(key="caplife_six_upload_forget").click().run()
    assert not any("Using **bench.csv**" in c.value for c in app.caption)
    assert not app.metric


def test_train_the_ai_report_pdf_and_excel_match_the_page():
    import io
    from openpyxl import load_workbook
    from pypdf import PdfReader
    from caplife.train_report import pdf_bytes, xlsx_bytes
    app = open_workspace("Train The AI")
    upload_rul_example(app)
    app.radio(key="caplife_rul_split_v2").set_value("One test experiment").run()
    app.selectbox(key="caplife_rul_calibration").set_value("SYN_EXP_C").run()
    app.selectbox(key="caplife_rul_test").set_value("SYN_EXP_B").run()
    next(b for b in app.button if b.label == "Train and test the model").click().run()
    assert not app.exception
    view = app.session_state["caplife_rul_report_view"]
    assert view.source == "example_measurements.csv and example_outcomes.csv" and view.passed
    pdf = pdf_bytes(view)
    assert pdf.startswith(b"%PDF")
    text = " ".join(page.extract_text() for page in PdfReader(io.BytesIO(pdf)).pages)
    for heading in ("1 · Data used", "2 · Test on capacitors the model never saw", "3 · Verdict", "Passed."):
        assert heading in text
    # No heading is left alone at the foot of a page, and the model table is never split.
    pages = [page.extract_text() for page in PdfReader(io.BytesIO(pdf)).pages]
    for first, then in (("3 · Verdict", "Passed."), ("2 · Test on capacitors the model never saw", "Average lifetime only")):
        assert any(first in page and then in page for page in pages), (first, then)
    assert "Remaining-life forecasts" not in text
    sheets = load_workbook(io.BytesIO(xlsx_bytes(view))).sheetnames
    assert sheets[0] == "Overview" and {"Model comparison", "Test results"} <= set(sheets)
    assert "Forecasts" not in sheets


def test_too_few_capacitors_to_train_turn_the_button_off_with_the_reason():
    import io
    measurements, outcomes = example_csvs()
    few = pd.read_csv(io.BytesIO(outcomes), dtype=str, keep_default_na=False).head(5)
    app = open_workspace("Train The AI")
    uploaders = app.get("file_uploader")
    uploaders[0].upload("m.csv", measurements, "text/csv")
    uploaders[1].upload("o.csv", few.to_csv(index=False).encode(), "text/csv")
    app.run()
    assert not app.exception, app.exception
    assert next(b for b in app.button if b.label == "Train and test the model").disabled
    assert any("at least 15 capacitors with outcomes" in i.value and "These files have 5 capacitors" in i.value
               for i in app.info)


def test_train_the_ai_names_the_bad_file_and_flags_outcome_mistakes_on_upload():
    import io
    measurements, outcomes = example_csvs()

    def upload(measurement_file: bytes, outcome_file: bytes):
        app = open_workspace("Train The AI")
        uploaders = app.get("file_uploader")
        uploaders[0].upload("m.csv", measurement_file, "text/csv")
        uploaders[1].upload("o.csv", outcome_file, "text/csv")
        app.run()
        assert not app.exception, app.exception
        assert not [b for b in app.button if b.label == "Train and test the model"]  # nothing to train yet
        return " ".join(e.value for e in app.error)

    # The two files in each other's boxes: the error names the file and says it looks like the other one.
    swapped = upload(outcomes, measurements)
    assert "The measurement file could not be read" in swapped and "It looks like the outcome file" in swapped
    assert "The outcome file could not be read: The file is empty." in upload(measurements, b"")
    # A mistake in the outcomes shows before any training, not after a click.
    frame = pd.read_csv(io.BytesIO(outcomes), dtype=str, keep_default_na=False)
    ghost = pd.concat([frame, frame.head(1).assign(Cap_ID="GHOST-1")]).to_csv(index=False).encode()
    assert "Outcome rows name capacitors with no measurements: GHOST-1" in upload(measurements, ghost)
    broken = frame.assign(Failure_mode="broken").to_csv(index=False).encode()
    assert "Failure Mode must be limit, sudden or blank" in upload(measurements, broken)


def test_suggested_model_names_drop_the_measurements_part_of_the_file_name():
    from caplife.rul_page import _model_name
    assert _model_name("batch_A_measurements.csv and batch_A_outcomes.csv") == "batch_A model"
    assert _model_name("Lab readings v2.xlsx and outcomes.xlsx") == "Lab readings v2 model"
    assert _model_name("Simulated example") == "Simulated example model"  # a saved dataset's or the example's name
    assert _model_name("measurements.csv and outcomes.csv") == "My model"



def test_train_the_ai_tests_every_experiment_in_turn_by_default():
    # Four fine-tuning runs (three test turns and the final model) of the two-part network: about 85 s alone.
    app = open_workspace("Train The AI", timeout=300)
    upload_rul_example(app)
    assert app.radio(key="caplife_rul_split_v2").value == "Every experiment in turn"
    assert not [s for s in app.selectbox if s.key == "caplife_rul_test"]  # no single test experiment to pick
    app.selectbox(key="caplife_rul_calibration").set_value("SYN_EXP_A").run()
    next(b for b in app.button if b.label == "Train and test the model").click().run()
    assert not app.exception, app.exception
    turns = next(d.value for d in app.dataframe if "Test experiment" in d.value)
    assert turns["Test experiment"].tolist() == ["SYN_EXP_B", "SYN_EXP_C", "SYN_EXP_D"]
    view = app.session_state["caplife_rul_report_view"]
    # Every capacitor outside the calibration experiment is tested once, by a model that never saw its experiment.
    assert view.test_table["Experiment"].nunique() == 3 and len(view.test_table) == turns["Test capacitors"].sum()
    assert view.turns is not None and view.split.startswith("Every experiment in turn")


def test_files_are_read_without_a_column_matching_step():
    """Common column-name variants are recognised; a file without a capacitor ID or time column gets a clear error."""
    from caplife.six_rul import example_fleet
    measurements, _ = example_fleet()
    lab = measurements[["Cap_ID", "Hours", "Capacitance_uF", "ESR_ohm"]].rename(columns={
        "Cap_ID": "Capacitor ID", "Hours": "Time (days)", "Capacitance_uF": "Capacitance (uF)", "ESR_ohm": "ESR (ohm)"})
    lab["Time (days)"] /= 24
    app = open_workspace("Monitor and Predict")
    app.get("file_uploader")[0].upload("lab.csv", lab.to_csv(index=False).encode(), "text/csv").run()
    assert not app.exception, app.exception
    assert not any(e.label.startswith("Columns of") for e in app.expander)
    assert metric(app, "Capacitors") == "12"
    app.get("file_uploader")[0].upload("odd.csv", b"Label,Clock\nA,0\nA,10\n", "text/csv").run()
    assert any("Could not find a Cap_ID or Hours column" in e.value for e in app.error)


def test_monitor_offers_only_your_own_data():
    app = open_workspace("Monitor and Predict")
    assert app.radio(key="caplife_six_source").options == ["Upload my data", "My saved datasets"]
    # A visitor whose session still remembers the example choice gets the upload instead.
    returning = AppTest.from_file(APP, default_timeout=120)
    returning.session_state[MAIN_KEY] = MONITOR
    returning.session_state["caplife_six_source"] = "Use simulated example capacitors"
    returning.run()
    assert not returning.exception, returning.exception
    assert returning.radio(key="caplife_six_source").value == "Upload my data"


def test_train_the_ai_offers_only_your_own_data():
    app = open_workspace("Train The AI")
    assert app.radio(key="caplife_rul_source").options == ["Upload my data", "My saved datasets",
                                                           "Train a saved model again"]
    returning = AppTest.from_file(APP, default_timeout=120)
    returning.session_state[MAIN_KEY] = TRAIN
    returning.session_state["caplife_rul_source"] = "Use simulated example capacitors"
    returning.run()
    assert not returning.exception, returning.exception
    assert returning.radio(key="caplife_rul_source").value == "Upload my data"


def test_removing_a_file_with_its_cross_forgets_it_and_stays_on_the_page():
    app = open_workspace("Monitor and Predict")
    upload_example(app)
    assert metric(app, "Capacitors") == "12"
    app.get("file_uploader")[0].clear().run()  # the × on the uploaded file
    assert not app.exception, app.exception
    assert app.sidebar.radio(key=MAIN_KEY).value == MONITOR
    assert not app.metric and not any("uploaded earlier" in c.value for c in app.caption)


def test_the_monitor_template_uploads_as_one_example_capacitor():
    app = open_workspace("Monitor and Predict")
    from caplife.rul_workflow import monitor_template_csv
    payload = monitor_template_csv().encode()
    app.get("file_uploader")[0].upload("template.csv", payload, "text/csv").run()
    assert not app.exception, app.exception
    assert metric(app, "Capacitors") == "1"


def test_the_monitor_template_has_readable_headers_that_all_read_back():
    from caplife.file_reader import read_measurement_file
    from caplife.rul_workflow import monitor_template_csv
    from caplife.six_rul_page import ACTUAL_FAILURE, CONDITION_COLUMNS, SIGNALS
    text = monitor_template_csv()
    assert text.startswith("\ufeff")  # so Excel opens it as UTF-8 and shows °C
    assert text[1:].splitlines()[0] == (
        "Cap_ID,Hours,Capacitance (uF),ESR (ohm),Leakage Current (uA),Case Expansion (um),H2 Generated (mL),"
        "Internal Pressure (kPa),Ambient Temperature (°C),Core Temperature (°C),Rated Temperature (°C),"
        "Applied Voltage (V),Rated Voltage (V),Applied Ripple (A),Rated Ripple (A),Operating Frequency (Hz),"
        "Rated Life (h),Actual Failure (h)")
    frame, _ = read_measurement_file(text.encode(), "caplife_six_parameter_template.csv")
    assert set(frame.columns) == {"Cap_ID", "Hours", *SIGNALS, *CONDITION_COLUMNS, ACTUAL_FAILURE}


def test_actual_failure_ages_show_on_the_fleet_and_the_remaining_life_chart():
    from caplife import six_rul_page as page
    from caplife.six_rul import example_fleet
    app = open_workspace("Monitor and Predict")
    measurements, _ = example_fleet()
    last = measurements.groupby("Cap_ID")["Hours"].transform("max")
    payload = measurements.assign(Actual_failure_h=last + 400).to_csv(index=False).encode()
    app.get("file_uploader")[0].upload("tested.csv", payload, "text/csv").run()
    assert not app.exception, app.exception
    assert metric(app, "Inside 80% Range").endswith(" of 12")
    fleet = app.dataframe[0].value
    assert {"Actual Failure Age (h)", "Actual Failure vs 80% Range"} <= set(fleet.columns)
    order = list(fleet.columns)
    assert order.index("Status") + 1 == order.index("Actual Failure Age (h)")
    # No predicted remaining life or end-of-life age in the fleet table: it would give the answers away.
    assert not {"Probable Remaining Life (h)", "Remaining Life, 80% Range (h)", "Predicted EOL Age (h)",
                "Predicted EOL, 80% Range"} & set(order)
    assert set(fleet["Status"]) == {"Failed"}  # every capacitor has an actual failure age: all out of service
    assert metric(app, "Still Running") == "0" and metric(app, "Failed") == "12"
    assert metric(app, "Shortest Life Left") == "—"
    chart = app.session_state[page.REPORT_VIEW].sections[-1].charts[0][1].to_dict()
    tips = json.dumps(chart)
    assert page.ACTUAL in tips and "Actual Failure Age (h)" in tips


def test_failed_capacitors_are_marked_failed_and_left_out_of_attention():
    from caplife.six_rul import example_fleet
    app = open_workspace("Monitor and Predict")
    measurements, _ = example_fleet()
    last = measurements.groupby("Cap_ID")["Hours"].transform("max")
    failed = measurements["Cap_ID"].isin(["DEMO_02", "DEMO_04"])
    payload = measurements.assign(Actual_failure_h=(last + 50).where(failed)).to_csv(index=False).encode()
    app.get("file_uploader")[0].upload("mixed.csv", payload, "text/csv").run()
    assert not app.exception, app.exception
    fleet = app.dataframe[0].value
    assert fleet.set_index("Capacitor").loc[["DEMO_02", "DEMO_04"], "Status"].eq("Failed").all()
    assert fleet.set_index("Capacitor").drop(["DEMO_02", "DEMO_04"])["Actual Failure Age (h)"].eq("").all()
    assert metric(app, "Still Running") == str(len(fleet) - 2) and metric(app, "Failed") == "2"
    assert not any("Maintenance planning" in header.value for header in app.subheader)  # no planning section
    assert metric(app, "Inside 80% Range").endswith(" of 2")
    app.selectbox(key="caplife_six_device").set_value("DEMO_02").run()
    assert any("DEMO_02 failed at" in message.value for message in app.info)


def test_a_capacitor_past_its_limit_counts_as_failed_not_running():
    from caplife.six_rul import example_fleet
    app = open_workspace("Monitor and Predict")
    measurements, _ = example_fleet()
    # DEMO_01's capacitance falls past its 20% limit at the newest reading; no Actual_failure_h column.
    newest = measurements.loc[measurements["Cap_ID"].eq("DEMO_01"), "Hours"].max()
    worn = measurements["Cap_ID"].eq("DEMO_01") & measurements["Hours"].eq(newest)
    first = measurements.loc[measurements["Cap_ID"].eq("DEMO_01"), "Capacitance_uF"].iloc[0]
    payload = measurements.assign(Capacitance_uF=measurements["Capacitance_uF"].mask(worn, 0.7 * first))
    app.get("file_uploader")[0].upload("worn.csv", payload.to_csv(index=False).encode(), "text/csv").run()
    assert not app.exception, app.exception
    fleet = app.dataframe[0].value.set_index("Capacitor")
    assert fleet.loc["DEMO_01", "Status"] == "End of life"
    assert metric(app, "Failed") == "1" and metric(app, "Still Running") == str(len(fleet) - 1)
    shortest = float(metric(app, "Shortest Life Left").split()[0].replace(",", ""))
    assert shortest > 0


def test_the_page_is_kept_in_the_web_address():
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params["workspace"] = "train"  # e.g. after a refresh, or the app restarting
    app.run()
    assert not app.exception, app.exception
    assert app.header[0].value == "Train The AI"
    app.sidebar.radio(key=MAIN_KEY).set_value(MONITOR).run()
    assert app.query_params["workspace"] == ["monitor"] or app.query_params["workspace"] == "monitor"
    app.sidebar.button(key="caplife_brand_home").click().run()
    assert "workspace" not in app.query_params


def test_life_ranges_keep_a_tenth_of_a_thousand_hours_and_their_unit_with_the_number():
    from caplife.six_rul_page import _compact, _compact_range
    assert _compact(480) == "480" and _compact(6_640) == "6.6k" and _compact(61_420) == "61.4k"
    assert _compact(123_400) == "123k"
    # whole thousands from 10k up once showed 11,558-12,594 h as "12k-13k"
    assert _compact_range(11_558, 12_594) == "11.6–12.6k h"
    assert _compact_range(4_495, 5_753) == "4.5–5.8k h"
    assert _compact_range(480, 1_210) == "480–1.2k h"
    assert _compact_range(98_000, 140_000) == "98.0k–140k h"
