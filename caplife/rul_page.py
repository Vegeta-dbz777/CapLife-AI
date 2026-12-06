"""Streamlit page: train and test a neural remaining-life model on the user's own data."""
from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict

import altair as alt

from caplife.wording import count
from caplife.chart_hover import hoverable
from caplife.six_rul_page import ZOOM_HELP, _show_zoomable
from caplife.train_report import TrainView, pdf_bytes, xlsx_bytes
import pandas as pd
import streamlit as st

from caplife.tables import table

from caplife.accounts import models_to_train_again, save_controls, save_model_controls, saved_picker
from caplife.measurement_review import read_experimental_csv
from caplife.upload_ui import kept_file_uploader, show_notes
from caplife.real_data import RealDataValidationError
from caplife.versioning import code_version
from caplife.rul_workflow import (
    MAX_CENSOR_CONTRADICTIONS, MIN_CALIBRATION_DEVICES, MIN_TEST_COVERAGE, MIN_TEST_DEVICES,
    MIN_TEST_FAILURES, MIN_TRAINING_DEVICES, SPLIT_BY_DEVICE, SPLIT_BY_EXPERIMENT, SPLIT_ROTATE,
    TEMPLATE_HELP, measurement_template_csv, outcome_template_csv, read_outcomes,
    run_rul_workflow,
)

UPLOAD, SAVED = "Upload my data", "My saved datasets"
RETRAIN = "Train a saved model again"
RETRAIN_KEY = "caplife_rul_retrain_model"  # the saved model being trained again (its ID)
REPORT_VIEW = "caplife_rul_report_view"  # the results as last shown, for the reports (and tests)
LIMITS_KEY = "caplife_rul_limit_"
INPUT_ERRORS = (RealDataValidationError, ValueError, pd.errors.ParserError,
                pd.errors.EmptyDataError, UnicodeError)


# The last few training results, shared by every visitor (the same files and settings give the same result).
# Kept here rather than in st.cache_data so the page can show training progress while a result is made.
_RESULTS: OrderedDict = OrderedDict()
_RESULTS_LOCK = threading.Lock()
MAX_RESULTS = 8


def _run(measurements: bytes, outcomes: bytes, method: str, calibration: str | None, test: str | None,
         limits: dict | None = None, settings: tuple[str, str] = ("hours", "auto"), progress=None) -> dict:
    # Keyed by code_version() so results from an older model version are never reused after an update.
    key = hashlib.sha256(json.dumps([hashlib.sha256(measurements).hexdigest(), hashlib.sha256(outcomes).hexdigest(),
                                     method, calibration, test, limits or {}, list(settings), code_version()],
                                    sort_keys=True).encode()).hexdigest()
    with _RESULTS_LOCK:
        if key in _RESULTS:
            _RESULTS.move_to_end(key)
            return _RESULTS[key]
    time_unit, pressure = settings
    result = run_rul_workflow(read_experimental_csv(measurements, time_unit=time_unit, pressure=pressure),
                              read_outcomes(outcomes, time_unit), method, calibration, test, limits, progress)
    with _RESULTS_LOCK:
        _RESULTS[key] = result
        while len(_RESULTS) > MAX_RESULTS:
            _RESULTS.popitem(last=False)
    return result


def _hours(value) -> str:
    return "—" if pd.isna(value) else f"{value:,.0f}"


def _model_name(source: str) -> str:
    """A suggested name for a model trained on this data: "Lab run 3 model", "batch_A model" (from batch_A_measurements.csv)."""
    import re
    stem = source.split(" and ")[0].rsplit(".", 1)[0] if source.endswith((".csv", ".xlsx")) or " and " in source \
        else source
    stem = re.sub(r"[\s_\-]*(measurements?|readings?|history)$", "", stem, flags=re.IGNORECASE).strip(" _-")
    return f"{stem or 'My'} model"


def _model_info(result: dict, context: dict) -> dict:
    """What a saved model was trained on and how it did on its test, for My Data (and Monitor and Predict)."""
    from caplife.real_data import MEASUREMENTS
    from caplife.six_rul import CONDITION_LABELS
    score = lambda name: {"miss_h": result["report"]["models"][name]["mean_distance_to_observed_window_h"],
                          "inside": result["report"]["models"][name]["definite_80pct_band_coverage_observed_events"]}
    return {
        "trained_on": context["source"], "split": context["split"], "endpoint": result["audit"]["endpoint"],
        "limits": result["limits"], "parameters": list(result["parameters"]),
        "parameter_names": [MEASUREMENTS[signal][0].split(" (")[0] for signal in result["parameters"]],
        "conditions": [CONDITION_LABELS[name] for name in result["operating_conditions"]],
        "scores": {"trained": score("trained"), "built_in": score("built_in"), "average": score("intercept_only")},
        "failure_modes": result["failure_modes"], "sudden": result["model"].sudden is not None,
        "tested": [list(row) for row in result["tested"]], "warnings": list(result.get("warnings", [])),
        "settings": context.get("settings", {}),
    }


def _reason_list(reasons: dict) -> str:
    return "\n".join(f"- **{device}**: {reason}" for device, reason in reasons.items())


def _test_chart(rows: pd.DataFrame, hours: tuple[float, float] | None = None, brush: bool = False) -> alt.LayerChart:
    """Each test capacitor on its own row: the neural network's predicted failure age and 80% range (purple),
    what was observed (teal: the failure window, or a triangle where it was still working when testing
    stopped) and when the forecast was made (grey tick). Styled and hovered like Monitor and Predict's charts;
    ``hours`` zooms it and ``brush`` lets a drag select hours."""
    from caplife.six_rul_page import DIVIDER, PURPLE, TEAL, _clipped, _zoom_layers
    failed = rows["Found failed by (h)"].notna()
    data = pd.DataFrame({
        "Capacitor": rows["Capacitor"], "Hours": rows["Predicted failure age (h)"],
        "low": rows["80% range from (h)"], "high": rows["80% range to (h)"], "made": rows["Forecast made at (h)"],
        "lower": rows["Last seen working (h)"], "upper": rows["Found failed by (h)"], "result": rows["Result"],
    })
    data["range"] = [f"{low:,.0f} – {high:,.0f}" for low, high in zip(data["low"], data["high"])]
    y = alt.Y("Capacitor:N", sort=None, title=None)
    scale = alt.Scale(domain=list(hours), nice=False) if hours else alt.Undefined
    x = alt.X("Hours:Q", title="Capacitor age (h)", scale=scale)
    hour = lambda field, title: alt.Tooltip(f"{field}:Q", title=title, format=",.0f")
    point = alt.Tooltip("point:N", title="Point")
    predicted = data.assign(point="Predicted failure")
    predicted_tip = [point, alt.Tooltip("Capacitor:N"), hour("Hours", "Predicted failure age (h)"),
                     alt.Tooltip("range:N", title="80% range (h)"), alt.Tooltip("result:N", title="Result")]
    observed = data.loc[failed.to_numpy()].assign(point="Observed failure")
    observed_tip = [point, alt.Tooltip("Capacitor:N"), hour("lower", "Last seen working (h)"),
                    hour("upper", "Found failed by (h)")]
    running = data.loc[~failed.to_numpy()].assign(point="Still working when testing stopped", Hours=lambda f: f["lower"])
    running_tip = [point, alt.Tooltip("Capacitor:N"), hour("Hours", "Last check (h)")]
    made = data.assign(point="Forecast made", Hours=data["made"])
    made_tip = [point, alt.Tooltip("Capacitor:N"), hour("Hours", "Age (h)")]
    layers = [
        alt.Chart(predicted).mark_bar(height=14, opacity=.32, color=PURPLE, cornerRadius=3).encode(
            y=y, x=alt.X("low:Q", title="Capacitor age (h)", scale=scale), x2="high:Q", tooltip=predicted_tip),
        alt.Chart(observed).mark_bar(height=6, color=TEAL, cornerRadius=2).encode(
            y=y, x=alt.X("lower:Q", scale=scale), x2="upper:Q", tooltip=observed_tip),
        alt.Chart(made).mark_tick(thickness=2, size=18, color=DIVIDER).encode(y=y, x=x, tooltip=made_tip),
        alt.Chart(running).mark_point(shape="triangle-right", filled=True, size=80, color=TEAL, opacity=1).encode(
            y=y, x=x, tooltip=running_tip),
        alt.Chart(predicted).mark_point(filled=True, size=60, color=PURPLE, opacity=1).encode(
            y=y, x=x, tooltip=predicted_tip),
    ]
    hovers = [*hoverable(predicted, x, y, predicted_tip, PURPLE), *hoverable(running, x, y, running_tip, TEAL),
              *hoverable(made, x, y, made_tip, DIVIDER)]
    if brush:  # at the bottom: a double-click anywhere on the chart resets the zoom
        ages = pd.concat([data["low"], data["high"], data["lower"], data["upper"], data["made"]]).dropna()
        layers[:0] = _zoom_layers(*(hours or (float(ages.min()), float(ages.max()))), exact=bool(hours))
    # Enough room per row that every capacitor label is drawn.
    return _clipped(alt.layer(*layers, *hovers).properties(height=max(160, 44 * len(data))), bool(hours))


TESTED_NOTE = ("Answers about conditions, limits or parameters outside these come from what the AI knew "
               "before training on your data.")
TEST_LEGEND = ("**Purple**: predicted failure age and its 80% range · **Teal**: when it actually failed (▶ still "
               "working when testing stopped) · **Grey tick**: when the forecast was made")


def _apply_settings(settings: dict) -> None:
    """Fill in the limits and split a saved model was trained with."""
    from caplife.six_rul import LIMIT_KEYS
    from caplife.six_rul_page import _shown_limit
    for signal, limit_key in LIMIT_KEYS.items():
        if limit_key in settings.get("limits", {}):
            st.session_state[LIMITS_KEY + signal] = _shown_limit(signal, settings["limits"][limit_key])
    from caplife.six_rul_page import TEMPERATURE_INPUTS
    for name in TEMPERATURE_INPUTS:  # activation energies and ripple heating (older models may lack some)
        if name in settings.get("limits", {}):
            st.session_state[LIMITS_KEY + name] = float(settings["limits"][name])
    labels ={SPLIT_ROTATE: ROTATE, SPLIT_BY_EXPERIMENT: ONE_TEST, SPLIT_BY_DEVICE: BY_CAPACITOR}
    if settings.get("method") in labels:
        st.session_state["caplife_rul_split_v2"] = labels[settings["method"]]
    for key, value in (("caplife_rul_calibration", settings.get("calibration")),
                       ("caplife_rul_test", settings.get("test"))):
        if value is not None:
            st.session_state[key] = value


def _retrain_inputs() -> dict | None:
    """A saved model's own training data, with any newer readings and outcomes added on top."""
    from caplife.fine_tune import describe
    from caplife.retrain import merge_measurements, merge_outcomes, training_data
    models = models_to_train_again()
    if models is None:
        return None
    ready = {model_id: (name, files) for model_id, name, files in models if training_data(files) is not None}
    if not ready:
        st.info("None of your saved models can be trained again yet: only models saved from now on keep the data "
                "they were trained on. Train one with your files under **Upload my data** and save it.")
        return None
    if st.session_state.get(RETRAIN_KEY) not in ready:
        st.session_state[RETRAIN_KEY] = next(iter(ready))
    model_id = st.selectbox("Model to train again", tuple(ready), format_func=lambda key: ready[key][0],
                            key=RETRAIN_KEY, persist_state="session",
                            help="Its data and the limits and split it was trained with are filled in. Add newer "
                                 "readings or outcomes below: a capacitor in both takes its outcome from the new "
                                 "file.")
    name, files = ready[model_id]
    info = describe(files)
    if st.session_state.get("caplife_rul_retrain_applied") != model_id:
        st.session_state["caplife_rul_retrain_applied"] = model_id
        _apply_settings(info.get("settings", {}))
    data = training_data(files)
    left, right = st.columns(2)
    with left:
        measurements = kept_file_uploader("New measurements", key="caplife_rul_new_measurements")
    with right:
        outcomes = kept_file_uploader("New outcomes", key="caplife_rul_new_outcomes")
    notes, added, changed = [], [], False
    for kind, upload, merge in (("measurements", measurements, merge_measurements),
                                ("outcomes", outcomes, merge_outcomes)):
        if upload is None:
            continue
        if upload.size > 8 * 1024 * 1024:
            st.error(f"{upload.name} exceeds the 8 MB limit.")
            return None
        try:
            before = data[kind]
            data[kind], note = merge(before, upload.getvalue())
            changed = changed or data[kind] != merge(before, before)[0]  # (the merge rewrites the file)
        except INPUT_ERRORS as error:
            st.error(f"{upload.name} could not be added: {error}")
            return None
        notes.append(note)
        added.append(upload.name)
    source = f"{info.get('trained_on', name)}" + (f" plus {' and '.join(added)}" if added else "")
    blocked = (None if changed else
               f"Upload new measurements, new outcomes or both to train “{name}” again: without new data there is "
               "nothing new to train on." if not added else
               f"{' and '.join(added)} add nothing new to “{name}”'s data: every reading and outcome in them is "
               "already there. Upload newer readings or outcomes to train it again.")
    return {"measurements": data["measurements"], "outcomes": data["outcomes"], "source": source,
            "replaces": (model_id, name), "notes": notes, "blocked": blocked}


def _inputs() -> dict | None:
    if st.session_state.get("caplife_rul_source") not in (UPLOAD, SAVED, RETRAIN):  # e.g. the removed example
        st.session_state.pop("caplife_rul_source", None)
    source = st.radio("Data", (UPLOAD, SAVED, RETRAIN), horizontal=True, key="caplife_rul_source",
                      persist_state="session",
                      help="Upload your measurement and outcome files, open ones you saved to your account, or train "
                           "a saved model again: the data it was trained on, with newer readings and outcomes "
                           "added.")
    if source == RETRAIN:
        return _retrain_inputs()
    found = _plain_inputs(source)
    return None if found is None else {"measurements": found[0], "outcomes": found[1], "source": found[2],
                                       "replaces": None, "notes": []}


def _plain_inputs(source: str) -> tuple[bytes, bytes, str] | None:
    if source == SAVED:
        picked = saved_picker("train_rul", "caplife_rul")
        return None if picked is None else (picked[0]["measurements"], picked[0]["outcomes"], picked[1])

    left, right = st.columns(2)
    with left:
        measurements = kept_file_uploader("Measurement history (CSV or Excel)", key="caplife_rul_measurements")
        st.download_button("Download measurement template", measurement_template_csv(),
                           "caplife_rul_measurements_template.csv", mime="text/csv", help=TEMPLATE_HELP)
    with right:
        outcomes = kept_file_uploader("Outcomes (CSV or Excel)", key="caplife_rul_outcomes")
        st.download_button("Download outcome template", outcome_template_csv(),
                           "caplife_rul_outcomes_template.csv", mime="text/csv",
                           help="Three example outcomes: EXAMPLE-01 reached its capacitance limit between its checks at "
                                "1,900 and 2,000 h; EXAMPLE-02 failed suddenly (open circuit) between 1,400 and "
                                "1,500 h; EXAMPLE-03 was still working at its last check, so Failure_by_h is left "
                                "blank. Failure_mode is optional: limit or sudden. Replace them with one row per "
                                "capacitor of your own.")
    st.caption("Uploads are processed on the app server and are not stored unless you sign in and save them.")
    if measurements is None or outcomes is None:
        return None
    for upload in (measurements, outcomes):
        if upload.size > 8 * 1024 * 1024:
            st.error(f"{upload.name} exceeds the 8 MB limit.")
            return None
    save_controls("train_rul", {"measurements": measurements.getvalue(), "outcomes": outcomes.getvalue()},
                  measurements.name.rsplit(".", 1)[0], "caplife_rul")
    return measurements.getvalue(), outcomes.getvalue(), f"{measurements.name} and {outcomes.name}"


def _limit_inputs(measured: tuple[str, ...], heating_used: bool = True) -> dict:
    """The end-of-life limits that defined failure in the user's test: six boxes like Monitor and Predict's. The core
    heating box is greyed out when no capacitor needs its core temperature estimated (``heating_used`` False)."""
    from caplife.six_rul import LIMIT_KEYS
    from caplife.six_rul_page import LIMIT_INPUTS, _shown_limit, _stored_limit
    from caplife.six_sim import EOL_LIMITS, LIMIT_RANGES, SIGNALS
    key = lambda signal: LIMITS_KEY + signal

    from caplife.six_rul_page import TEMPERATURE_HELP, TEMPERATURE_INPUTS
    from caplife.six_sim import HEATING_KEY

    def reset():
        for signal in SIGNALS:
            st.session_state[key(signal)] = _shown_limit(signal, EOL_LIMITS[LIMIT_KEYS[signal]])
        for name, (*_, default) in TEMPERATURE_INPUTS.items():
            st.session_state[key(name)] = default

    with st.container(border=True):
        st.markdown("**End-of-life limits used in your test**",
                    help="The limits that defined failure for your capacitors: a capacitor reached end of life when "
                         "a parameter reached its limit. A failure that came while every parameter was still inside "
                         "its limits counts as a sudden failure (open circuit, short, vent). The trained model "
                         "predicts the time to these limits, and to any others you set later. Capacitance, ESR and "
                         "leakage are measured from each capacitor's first reading.")
        limits = {}
        for index, signal in enumerate(SIGNALS):
            if index % 3 == 0:  # one row of three at a time, so a phone stacks them in reading order
                columns = st.columns(3)
            label, step = LIMIT_INPUTS[signal]
            low, high = LIMIT_RANGES[LIMIT_KEYS[signal]]
            kwargs = {} if key(signal) in st.session_state else {
                "value": _shown_limit(signal, EOL_LIMITS[LIMIT_KEYS[signal]])}
            shown = columns[index % 3].number_input(
                label, min_value=_shown_limit(signal, low), max_value=_shown_limit(signal, high), step=step,
                format="%g", key=key(signal), persist_state="session", disabled=signal not in measured,
                help=("Not measured in your data." if signal not in measured else
                      f"Allowed: {_shown_limit(signal, low):g} to {_shown_limit(signal, high):g}."), **kwargs)
            limits[LIMIT_KEYS[signal]] = _stored_limit(signal, shown)
        st.markdown("**Temperature dependence of your series (Arrhenius)**",
                    help="Activation energies of your capacitor series, from its datasheet or your own aging tests "
                         "at two temperatures, and its core heating at the rated ripple current. The model counts time "
                         "in equivalent aging hours at 105 °C with these.")
        columns = st.columns(3)
        for column, (name, (label, step, shown, (low, high), default)) in zip(columns, TEMPERATURE_INPUTS.items()):
            kwargs = {} if key(name) in st.session_state else {"value": default}
            unit = "K" if name == HEATING_KEY else "eV"
            unused = name == HEATING_KEY and not heating_used
            note = ("Not used for your data: every capacitor's core temperature is recorded (it already includes the "
                    "ripple heating), or no ripple current is recorded. " if unused else "")
            limits[name] = float(column.number_input(
                label, min_value=low, max_value=high, step=step, format=shown, key=key(name), persist_state="session",
                disabled=unused, help=f"{note}{TEMPERATURE_HELP[name]} Allowed: {low:g} to {high:g} {unit}.", **kwargs))
        st.button("Reset to defaults", on_click=reset, key="caplife_rul_limits_reset")
    return limits


ROTATE, ONE_TEST, BY_CAPACITOR = "Every experiment in turn", "One test experiment", "By capacitor"


def _split_settings(experiments: list[str]) -> tuple[str, str | None, str | None]:
    options = {ROTATE: SPLIT_ROTATE, ONE_TEST: SPLIT_BY_EXPERIMENT, BY_CAPACITOR: SPLIT_BY_DEVICE}
    if st.session_state.get("caplife_rul_split_v2") not in options:  # e.g. a label from an earlier version
        st.session_state.pop("caplife_rul_split_v2", None)
    if len(experiments) >= 3:
        choice = st.radio("Choose the capacitors held out for testing", tuple(options), horizontal=True,
                          key="caplife_rul_split_v2", persist_state="session",
                          help="Every experiment in turn: one experiment calibrates the 80% range, and each other "
                               "experiment is the test once, with the model trained on the rest. The checks then "
                               "cover every one of those capacitors, so one unlucky experiment cannot decide the "
                               "verdict; the model you save is trained on every experiment except the calibration "
                               "one. Takes a few minutes, longer with more experiments. One test experiment: one experiment "
                               "calibrates, another tests and the rest train, quicker but decided by fewer "
                               "capacitors. By capacitor: about 20% of eligible capacitors go to calibration (at "
                               f"least {MIN_CALIBRATION_DEVICES}), 20% to testing (at least {MIN_TEST_DEVICES}) and the "
                               f"rest to training (at least {MIN_TRAINING_DEVICES}), fixed by each capacitor ID, not "
                               "by its outcome.")
    else:
        choice = BY_CAPACITOR
        st.caption("Splitting by experiment needs at least three experiments, so capacitors are split "
                   "individually. Test capacitors then share test conditions with training capacitors, "
                   "which makes the test easier than forecasting a new experiment.")
    method = options[choice]
    if method == SPLIT_BY_DEVICE:
        return method, None, None
    if method == SPLIT_ROTATE:
        left, _ = st.columns(2)
        calibration = left.selectbox("Calibration experiment", experiments, index=0, key="caplife_rul_calibration",
                                     persist_state="session",
                                     help="Sets the width of the 80% range; every other experiment is tested in turn.")
        return method, calibration, None
    left, right = st.columns(2)
    calibration = left.selectbox("Calibration experiment", experiments, index=0, key="caplife_rul_calibration", persist_state="session")
    test = right.selectbox("Test experiment", [e for e in experiments if e != calibration], index=0,
                           key="caplife_rul_test", persist_state="session",
                           help="All other experiments train the model.")
    return method, calibration, test


def _show_results(result: dict, attempts: int, context: dict) -> None:
    roles = result["roles"]
    by_role = result["experiments_by_role"]
    from caplife.real_data import MEASUREMENTS
    used = [MEASUREMENTS[signal][0].split(" (")[0] for signal in result["parameters"]]
    from caplife.six_rul import CONDITION_LABELS
    operating = [CONDITION_LABELS[name].lower() for name in result.get("operating_conditions", ())]
    split = (f" Training experiments: {', '.join(by_role['training'])}. Calibration: "
             f"{', '.join(by_role['calibration'])}. Test: {', '.join(by_role['test'])}."
             if by_role.get("test") else "")
    data_note = (f"Endpoint: {result['audit']['endpoint']}.{split} The training capacitors gave "
                 f"{result['training_landmarks']:,} readings to learn from. Parameters used (the ones every capacitor "
                 f"with an outcome has): {', '.join(used)}. "
                 + (f"Operating conditions used: {', '.join(operating)}." if operating else
                    "No operating condition is recorded for every capacitor with an outcome, so none is used."))
    st.subheader("1 · Data used", help=f"Endpoint: {result['audit']['endpoint']}.{split} The training capacitors "
                                       f"gave {result['training_landmarks']:,} readings to learn from.")
    row = st.container(horizontal=True, vertical_alignment="center", gap="small")
    tags = []
    for name in ("training", "calibration", "test"):
        colour = {"training": "blue", "calibration": "violet", "test": "orange"}[name]
        rotated = name == "test" and result.get("turns") is not None
        row.badge(f"{name.title()} {roles[name]}", color=colour,
                  help=f"{roles[name]} capacitors" + (f" from {', '.join(by_role[name])}" if by_role.get(name) else "")
                       + (", each tested by a model that never saw its experiment" if rotated else "")
                       + (". The final model trains on all of them" if name == "training" and result.get("turns")
                          is not None else "") + ".")
        tags.append((colour, f"{name.title()} {roles[name]}"))
    row.badge(f"Parameters {len(used)} of 6", icon=":material/monitoring:", color="gray",
              help=f"The ones every capacitor with an outcome has: {', '.join(used)}.")
    tags.append(("gray", f"Parameters {len(used)} of 6"))
    conditions_tag = f"Operating conditions {len(operating)}" if operating else "No operating conditions"
    row.badge(conditions_tag, icon=":material/thermostat:", color="gray",
              help=(f"Used: {', '.join(operating)}." if operating else
                    "No operating condition is recorded for every capacitor with an outcome, so none is used."))
    tags.append(("gray", conditions_tag))
    unused = result["forecast_devices"]
    unused_note = None
    if unused:  # readings without an outcome row: nothing to train or test on
        unused_note = (f"{count(len(unused), 'capacitor')} ({', '.join(list(unused)[:5])}"
                            f"{' …' if len(unused) > 5 else ''}) {'has' if len(unused) == 1 else 'have'} readings but "
                            "no outcome row, so they are not used here. To predict their remaining life, save the "
                            "model and use it on Monitor and Predict.")
        st.caption(unused_note)
    excluded = result["audit"]["devices_excluded"]
    if excluded:
        with st.expander(f"{count(len(excluded), 'capacitor')} with outcomes could not be used"):
            st.markdown(_reason_list(excluded))
    tested = pd.DataFrame(result["tested"], columns=["What", "Your data"])
    with st.expander("What your data tested", icon=":material/fact_check:"):
        st.markdown("\n".join(f"- **{what}:** {value}" for what, value in result["tested"]))
        st.caption(TESTED_NOTE)

    st.subheader("2 · Test on capacitors the model never saw",
                 help="Average miss is how far the predicted failure age fell outside each test capacitor's observed "
                      "failure window (zero when inside it). The built-in model, as it is before training on your "
                      "data, and the average-lifetime guess show whether your trained model adds anything. In the "
                      "chart, purple is your trained model's predicted failure age and its 80% range; teal is when "
                      "each test capacitor actually failed (between last seen working and found failed), or a "
                      "triangle where it was still working when testing stopped; the grey tick is when the forecast "
                      "was made." + ZOOM_HELP)
    table(
        result["model_table"], hide_index=True, width="stretch",
        column_config={
            "Model": st.column_config.TextColumn(pinned=True),
            "Failures inside 80% range": st.column_config.NumberColumn(format="percent"),
        },
    )
    turns = result.get("turns")
    if turns is not None:
        st.markdown("##### Each experiment as the test",
                    help="Each row is one turn: the model trained on the other experiments, calibrated on the "
                         "calibration experiment and tested on this one. The verdict below uses all turns together; "
                         "\"On its own\" says whether that turn alone would pass the same checks.")
        table(turns, hide_index=True, width="stretch", column_config={
            "Test experiment": st.column_config.TextColumn(pinned=True),
            "Failures inside 80% range": st.column_config.NumberColumn(format="percent")})
    test_rows = result["test_table"]
    test_key = "caplife_rul_zoom_test_" + hashlib.sha256(",".join(test_rows["Capacitor"]).encode()).hexdigest()[:12]
    test_charts = _show_zoomable([(test_key, lambda hours: (TEST_LEGEND, _test_chart(test_rows, hours, brush=True)))],
                                 columns=1)
    with st.expander("Each test capacitor"):
        table(result["test_table"], hide_index=True, width="stretch",
                     column_config={"Capacitor": st.column_config.TextColumn(pinned=True)})

    checks = (f"Checks: at least {MIN_TEST_FAILURES} observed test failures; the 80% range contains at least "
              f"{MIN_TEST_COVERAGE:.0%} of them; the average miss is no worse than predicting the average lifetime; "
              f"at most {MAX_CENSOR_CONTRADICTIONS:.0%} of still-working test capacitors get a range that ends before "
              "their last check. Passing shows the model worked on these test capacitors under these test "
              "conditions, not under different ones.")
    st.subheader("3 · Verdict", help=checks)
    verdict = ("**Passed.** Your trained model met every check on the test capacitors. Save it to predict your "
               "capacitors' remaining life on Monitor and Predict." if result["passed"] else
               "**Not passed.** Your trained model did not pass, so it cannot be saved:")
    if result["passed"]:
        st.success(verdict)
    else:
        st.warning(verdict + "\n\n" + "\n".join(f"- {reason}" for reason in result["reasons"]))
    warnings = list(result.get("warnings", []))
    if attempts > 1:
        warnings.append(f"You have trained {attempts} different settings (limits or split) on this data. Choosing "
                        "settings after seeing results weakens the test; report every one you tried.")
    for warning in warnings:
        st.warning(warning)
    if result["passed"]:
        save_model_controls(result["model"], _model_info(result, context), context["default_name"],
                            "caplife_rul_model", worse_than_built_in=bool(result.get("warnings")),
                            training=context.get("training"), replaces=context.get("replaces"))

    view = TrainView(
        source=context["source"], data_metrics=context["metrics"], split=context["split"],
        tags=tags, data_note=data_note, excluded=excluded, tested=tested, tested_note=TESTED_NOTE,
        model_table=result["model_table"],
        test_legend=TEST_LEGEND, test_chart=test_charts[0][1], test_table=result["test_table"].round(1),
        passed=result["passed"], verdict=verdict, reasons=[] if result["passed"] else list(result["reasons"]),
        checks=checks, warnings=warnings, unused_note=unused_note,
        turns=turns,
        tables={"Model comparison": result["model_table"],
                **({"Each experiment as the test": turns} if turns is not None else {}),
                "Test results": result["test_table"],
                "What your data tested": tested,
                "Not used": pd.DataFrame({"Capacitor": list(excluded), "Reason": list(excluded.values())})})
    st.session_state[REPORT_VIEW] = view

    st.subheader("Downloads", help="The PDF report is the page as shown; the Excel workbook has every table in "
                                   "full. Both are built when you click.")
    report = {**result["report"], "splits_tried_on_this_data_in_session": attempts}
    row = st.container(horizontal=True)
    row.download_button("Report (PDF)", lambda: pdf_bytes(view), "caplife_train_report.pdf", mime="application/pdf",
                        type="primary", icon=":material/picture_as_pdf:", key="caplife_rul_report_pdf")
    row.download_button("Report (Excel)", lambda: xlsx_bytes(view), "caplife_train_report.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        icon=":material/table_view:", key="caplife_rul_report_xlsx")
    row.download_button("Full report (JSON)", json.dumps(report, indent=2, allow_nan=False),
                        "caplife_rul_report.json", mime="application/json", icon=":material/data_object:")
    row.download_button("Test results (CSV)", result["test_table"].to_csv(index=False),
                        "caplife_rul_test_results.csv", mime="text/csv", icon=":material/download:")


def render() -> None:
    st.header("Train The AI",
              help="Upload measurement histories (any of the six parameters) and the recorded outcome of each tested "
                   "capacitor. CapLife trains the built-in AI further on some of your capacitors and tests it on "
                   "capacitors it never saw. If it passes, save it and use it on Monitor and Predict. The test "
                   "describes the uploaded capacitors and endpoint only; accuracy under other operating conditions, "
                   "product series or endpoints is untested. A research prototype, not a maintenance or safety tool.")

    payload = _inputs()
    if payload is None:
        return
    measurements, outcomes, source = payload["measurements"], payload["outcomes"], payload["source"]
    settings = ("hours", "auto")  # hours unless a column says Days or Weeks; gauge pressure is detected
    try:
        outcome_frame = read_outcomes(outcomes, settings[0])
        measurement_frame = read_experimental_csv(measurements, time_unit=settings[0], pressure=settings[1])
    except INPUT_ERRORS as error:
        st.error(f"The files could not be read: {error}")
        return
    show_notes(list(dict.fromkeys(payload["notes"] + measurement_frame.attrs.get("notes", [])
                                  + outcome_frame.attrs.get("notes", []))))
    experiments = sorted(outcome_frame["Experiment_ID"].astype(str).str.strip().unique()) \
        if "Experiment_ID" in outcome_frame else []
    measured = measurement_frame["Cap_ID"].astype(str).str.strip().nunique() if "Cap_ID" in measurement_frame else 0
    metrics = [("Capacitors measured", f"{measured}"), ("With an outcome", f"{len(outcome_frame)}"),
               ("Experiments", f"{len(experiments)}")]
    for card, (name, value) in zip(st.columns(3), metrics):
        card.metric(name, value)

    from caplife.six_sim import SIGNALS
    present = tuple(signal for signal in SIGNALS
                    if signal in measurement_frame and measurement_frame[signal].notna().any())
    from caplife.operating_conditions import ripple_heating_used
    heating_used = ("Cap_ID" in measurement_frame
                    and any(ripple_heating_used(group) for _, group in measurement_frame.groupby("Cap_ID", sort=False)))
    limits = _limit_inputs(present, heating_used)
    method, calibration, test = _split_settings(experiments)
    data_key = hashlib.sha256(measurements + b"\0" + outcomes).hexdigest()
    run_key = (data_key, json.dumps(limits, sort_keys=True), method, calibration, test)
    blocked = payload.get("blocked")
    needed = MIN_TRAINING_DEVICES + MIN_CALIBRATION_DEVICES + MIN_TEST_DEVICES
    if not blocked and len(outcome_frame) < needed:  # too few to train, calibrate and test: say so before a click
        blocked = (f"Training needs at least {needed} capacitors with outcomes: {MIN_TRAINING_DEVICES} to train, "
                   f"{MIN_CALIBRATION_DEVICES} to calibrate the 80% range and {MIN_TEST_DEVICES} to test. "
                   f"{'This data has' if payload.get('replaces') else 'These files have'} "
                   f"{count(len(outcome_frame), 'capacitor')} with an outcome.")
    if blocked:
        st.info(blocked, icon=":material/upload_file:")
    if st.button("Train and test the model", type="primary", disabled=bool(blocked)):
        tried = st.session_state.setdefault("caplife_rul_tried", {})
        tried.setdefault(data_key, set()).add(run_key[1:])
        st.session_state["caplife_rul_run"] = run_key
    if blocked or st.session_state.get("caplife_rul_run") != run_key:
        return
    bar = st.empty()
    try:
        result = _run(measurements, outcomes, method, calibration, test, limits, settings,
                      progress=lambda share, text: bar.progress(min(max(share, 0.0), 1.0), text=text))
    except INPUT_ERRORS as error:
        bar.empty()
        st.error(f"The model could not be trained: {error}")
        return
    bar.empty()
    attempts = len(st.session_state.get("caplife_rul_tried", {}).get(data_key, ()))
    split = {SPLIT_ROTATE: f"Every experiment in turn: {calibration} calibrates the 80% range, and each other "
                           "experiment is the test once, with the model trained on the rest. The model you save is "
                           f"trained on every experiment except {calibration}.",
             SPLIT_BY_EXPERIMENT: f"One test experiment: {calibration} calibrates the 80% range, {test} tests the "
                                  "model, and the other experiments train it.",
             SPLIT_BY_DEVICE: "Split by capacitor: about 20% of eligible capacitors calibrate the 80% range, 20% test "
                              "the model and the rest train it."}[method]
    replaces = payload["replaces"]
    default_name = replaces[1] if replaces else _model_name(source)
    _show_results(result, attempts, {
        "source": source, "metrics": metrics, "split": split, "default_name": default_name, "replaces": replaces,
        "training": {"measurements": measurements, "outcomes": outcomes},
        "settings": {"limits": limits, "method": method, "calibration": calibration, "test": test}})

