"""Streamlit page "Monitor and Predict": six-parameter health monitoring and neural RUL prediction."""
from __future__ import annotations

from base64 import b64encode
from html import escape
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from caplife.wording import count
from caplife.tables import table
from caplife.chart_hover import (NO_TOOLTIP, hoverable as _hoverable, hoverable_rule as _hoverable_rule,
                                 points_over_lines, restart_names)
from caplife.monitor_report import DISCLAIMER, ChartSection, MonitorReport, PageView, pdf_bytes, xlsx_bytes

from caplife.accounts import save_controls, saved_picker
from caplife.file_reader import read_measurement_file
from caplife.upload_ui import kept_file_uploader, show_notes
from caplife.real_data import RealDataValidationError, validate_real_measurements
from caplife.six_rul import (
    INDICATOR_LABELS, LIMIT_KEYS, MIN_READINGS, SixRULModel, current_limit_used, full_limits, limit_used,
    rating_inputs, subset_key, value_at_fraction,
)
from caplife import arrhenius
from caplife import operating_conditions as conditions
from caplife.six_sim import ATMOSPHERE_KPA, CONDITION_COLUMNS, EOL_LIMITS, LIMIT_RANGES, SIGNALS
from caplife.versioning import code_version

ARTIFACT_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "six_rul"
MODEL_KEY = "caplife_six_model_key"  # which model the page uses: built-in, or trained:<owner>:<id>
BUILT_IN_KEY = "built-in"
BUILT_IN, MINE = "Built-in model", "My trained model"
TRAINED_DISCLAIMER = ("Model trained on Train The AI: tested only on its own test capacitors; beyond those it relies on "
                      "simulated training. Not a maintenance or safety tool.")
UPLOAD, SAVED = "Upload my data", "My saved datasets"
UNITS = {"Capacitance_uF": "µF", "ESR_ohm": "Ω", "Leakage_uA": "µA", "Case_Expansion_um": "µm",
         "H2_Generated_mL_STP": "mL", "Pressure_Abs_kPa": "kPa"}
DIGITS = {"Capacitance_uF": 1, "ESR_ohm": 4, "Leakage_uA": 2, "Case_Expansion_um": 1,
          "H2_Generated_mL_STP": 2, "Pressure_Abs_kPa": 1}
# Hover values: two digits after the decimal point; ESR keeps four (its values are around 0.1 ohm).
HOVER_FORMAT = {signal: ",.4f" if signal == "ESR_ohm" else ",.2f" for signal in DIGITS}
# The six end-of-life limit inputs: label, the limit key, how the box shows it, and its step.
# ESR and leakage limits are entered as a rise in percent (100% rise = 2x the first reading).
LIMIT_INPUTS = {
    "Capacitance_uF": ("Capacitance loss (%)", 0.5),
    "ESR_ohm": ("ESR rise (%)", 5.0),
    "Leakage_uA": ("Leakage current rise (%)", 10.0),
    "Case_Expansion_um": ("Case expansion (µm)", 1.0),
    "H2_Generated_mL_STP": ("H₂ generated (mL)", 0.1),
    "Pressure_Abs_kPa": ("Internal pressure (kPa, absolute)", 5.0),
}
LIMITS_STATE = "caplife_six_limits"
CONDITIONS_STATE = "caplife_six_conditions"
REPORT_VIEW = "caplife_six_report_view"  # per capacitor: operating conditions the user changed
BADGE_COLORS = {"error": "red", "warning": "orange", "info": "green"}


def _shown_limit(signal: str, value: float) -> float:
    """A limit as its input box shows it."""
    return round((value - 1) * 100, 6) if signal in ("ESR_ohm", "Leakage_uA") else value


def _stored_limit(signal: str, shown: float) -> float:
    return 1 + shown / 100 if signal in ("ESR_ohm", "Leakage_uA") else float(shown)


def _limit_text(signal: str, limits: dict | None = None) -> str:
    value = full_limits(limits)[LIMIT_KEYS[signal]]
    if signal == "Capacitance_uF":
        return f"{value:g}% loss"
    if signal in ("ESR_ohm", "Leakage_uA"):
        return f"+{(value - 1) * 100:g}% ({value:g}× initial)"
    if signal == "Case_Expansion_um":
        return f"{value:g} µm bulge"
    if signal == "H2_Generated_mL_STP":
        return f"{value:g} mL"
    return f"{value:g} kPa vent"
TEAL, ORANGE, GREY = "#2f9e8f", "#d9822b", "#8a9a9a"
DIVIDER = "#9fb0bd"  # the latest reading: measured to the left, forecast to the right
PURPLE = "#8e6bd8"
ACTUAL = "#e0457b"  # a capacitor's actual failure age, when the file records it
ACTUAL_FAILURE = "Actual_failure_h"
GOLD = "#d9a514"  # changed operating conditions (opposite purple, which is the recorded-conditions forecast)  # forecasts: distinct from measured readings (teal) and limits (orange) in both themes
INPUT_ERRORS = (RealDataValidationError, ValueError, pd.errors.ParserError,
                pd.errors.EmptyDataError, UnicodeError)


# Each cache takes code_version() so an app update (new model, simulator or code) refreshes it.
@st.cache_resource(show_spinner=False)
def _load_model(version: str) -> SixRULModel:
    return SixRULModel(ARTIFACT_DIR)


@st.cache_resource(show_spinner="Loading your trained model…", max_entries=8)
def _load_trained(url: str, owner: str, model_id: int, version: str) -> SixRULModel:
    """A model the user saved on Train The AI, read from their own account (the key names the owner)."""
    from caplife.accounts import _open_store
    from caplife.fine_tune import load
    return load(_open_store(url, version).load(owner, model_id))


def _model_for(key: str) -> SixRULModel:
    """The built-in model, or ``trained:<owner>:<id>``: one the user trained and saved."""
    if key.startswith("trained:"):
        from caplife.accounts import storage_url
        owner, model_id = key.removeprefix("trained:").rsplit(":", 1)  # account IDs may contain ":"
        return _load_trained(storage_url(), owner, int(model_id), code_version())
    return _load_model(code_version())


def _model_key() -> str:
    return st.session_state.get(MODEL_KEY, BUILT_IN_KEY)


def _model() -> SixRULModel:
    """The model every prediction on the page comes from: built-in, or the trained one the user chose."""
    return _model_for(_model_key())


# Health is the share of a parameter's allowance to its limit that is still unused. "Good" needs
# under 30% of it used (for ESR, a rise of under 30% towards the 2x limit); past 60% is "Critical".
GOOD_HEALTH_PCT, WATCH_HEALTH_PCT = 70, 40


END_OF_LIFE = "End of life"  # the latest reading already meets an end-of-life limit


def _status(health: float, reached: bool) -> str:
    if reached:
        return END_OF_LIFE
    return "Good" if health >= GOOD_HEALTH_PCT else "Watch" if health >= WATCH_HEALTH_PCT else "Critical"


def _value_at(signal: str, baseline: pd.Series, used: float, limits: dict | None = None) -> float:
    """The parameter value at which the given fraction of its limit is used."""
    return float(value_at_fraction(signal, baseline, used, limits))


def _limit_value(signal: str, baseline: pd.Series, limits: dict | None = None) -> float:
    """The parameter's end-of-life limit in its own units."""
    return _value_at(signal, baseline, 1.0, limits)


def _hours(value) -> str:
    return "—" if value is None or pd.isna(value) else f"{value:,.0f} h"


def _compact(value: float) -> str:
    """Short enough that a range fits its card: 480, 6.6k, 61k."""
    return f"{value:,.0f}" if value < 1000 else f"{value / 1000:.1f}k" if value < 10_000 else f"{value / 1000:.0f}k"


def _load() -> tuple[pd.DataFrame, str] | None:
    if st.session_state.get("caplife_six_source") not in (UPLOAD, SAVED):  # e.g. the example choice, now removed
        st.session_state.pop("caplife_six_source", None)
    source = st.radio("Data", (UPLOAD, SAVED), horizontal=True, key="caplife_six_source", persist_state="session",
                      help="Upload a measurement file, or open one you saved to your account.")
    from caplife.rul_workflow import TEMPLATE_HELP, TEMPLATE_READINGS
    template = TEMPLATE_READINGS.loc[:, ["Cap_ID", "Hours", *SIGNALS, *CONDITION_COLUMNS]].assign(
        **{ACTUAL_FAILURE: ""}).to_csv(index=False)
    if source == SAVED:
        picked = saved_picker("six_parameter", "caplife_six")
        if picked is None:
            return None
        files, name = picked
        return _parse(files["measurements"], name, save=False)
    upload = kept_file_uploader("Measurement file (CSV or Excel)", key="caplife_six_upload")
    st.download_button("Download CSV template", template, "caplife_six_parameter_template.csv", mime="text/csv",
                       help=TEMPLATE_HELP + " Actual_failure_h is optional: for a capacitor that has already "
                                            "failed, the age it failed at, on its rows. The app then checks its "
                                            "prediction against it. Leave it blank otherwise.")
    st.caption("Uploads are processed on the app server and are not stored unless you sign in and save them.")
    if upload is None:
        return None
    if upload.size > 8 * 1024 * 1024:
        st.error(f"{upload.name} exceeds the 8 MB limit.")
        return None
    return _parse(upload.getvalue(), upload.name, save=True)


def _parse(payload: bytes, label: str, save: bool,
           settings: tuple[str, str] = ("hours", "auto")) -> tuple[pd.DataFrame, str] | None:
    try:
        raw, notes = read_measurement_file(payload, label, *settings)
        readings = validate_real_measurements(raw)
        failures = _actual_failures(raw)
    except INPUT_ERRORS as error:
        st.error(f"The file could not be used: {error}")
        return None
    if save:
        save_controls("six_parameter", {"measurements": payload}, label.rsplit(".", 1)[0], "caplife_six")
    present = [signal for signal in SIGNALS if signal in readings and readings[signal].notna().any()]
    if not present:
        st.error("The file has none of the six parameters.")
        return None
    kept, dropped_readings, unusable, empty = [], {}, [], []
    for device, group in readings.sort_values("Hours").groupby("Cap_ID", sort=True):
        # A capacitor's parameters are the ones measured in at least half of its readings; readings
        # missing one of them are left out, and nothing is filled in.
        own = [signal for signal in present if group[signal].notna().mean() >= 0.5]
        if not own:
            empty.append(str(device))
            continue
        complete = group.dropna(subset=own)
        if len(complete) < len(group):
            dropped_readings[str(device)] = len(group) - len(complete)
        # Capacitance, ESR and leakage are scored as ratios to the first reading, so it must be positive.
        ratio_based = [signal for signal in ("Capacitance_uF", "ESR_ohm", "Leakage_uA") if signal in own]
        if complete.empty or (complete.iloc[0][ratio_based] <= 0).any():
            unusable.append(str(device))
            continue
        complete = complete.copy()
        complete[[signal for signal in present if signal not in own]] = np.nan
        kept.append(complete)
    shown = lambda names: ", ".join(names[:5]) + (" …" if len(names) > 5 else "")
    if dropped_readings:
        notes.append("Left out readings missing one of their capacitor's parameters (no values were filled in): "
                     + shown([f"{device} ({count})" for device, count in dropped_readings.items()]) + ".")
    if empty:
        notes.append(f"Left out {count(len(empty), 'capacitor')} with no parameter in at least half of their readings: "
                     f"{shown(empty)}.")
    if unusable:
        notes.append(f"Left out {count(len(unusable), 'capacitor')} whose first reading has zero capacitance, ESR or "
                     f"leakage current, which cannot serve as a baseline: {shown(unusable)}.")
    show_notes(notes)
    if not kept:
        st.error("No capacitor has enough complete readings to assess.")
        return None
    combined = pd.concat(kept, ignore_index=True)
    recorded = conditions.recorded_columns(combined)  # operating conditions go to the model as well
    combined = combined.loc[:, ["Cap_ID", "Hours", *present, *recorded]]
    if failures:
        combined[ACTUAL_FAILURE] = combined["Cap_ID"].astype(str).map(failures)
    return combined, label


def _actual_failures(raw: pd.DataFrame) -> dict[str, float]:
    """Each capacitor's actual failure age from the optional Actual_failure_h column (blank where unknown)."""
    if ACTUAL_FAILURE not in raw or raw[ACTUAL_FAILURE].isna().all():
        return {}
    failures = {}
    for device, group in raw.assign(Cap_ID=raw["Cap_ID"].astype(str).str.strip()).groupby("Cap_ID", sort=True):
        given = group[ACTUAL_FAILURE].dropna().unique()
        if len(given) == 0:
            continue
        if len(given) > 1:
            raise RealDataValidationError(f"{device}: Actual_failure_h must be the same on every row of a capacitor "
                                          f"(found {', '.join(f'{value:g}' for value in given[:3])}).")
        if given[0] < group["Hours"].max():
            raise RealDataValidationError(f"{device}: Actual_failure_h ({given[0]:,.0f} h) is before its last reading "
                                          f"({group['Hours'].max():,.0f} h).")
        failures[str(device)] = float(given[0])
    return failures


@st.cache_data(show_spinner="Assessing capacitors…", max_entries=8)
def _assess_cached(measurements: pd.DataFrame, limits_json: str, planned_json: str, version: str,
                   model_key: str = BUILT_IN_KEY) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Each capacitor's readings as the model sees them and its assessment.

    Operating conditions a user changed replace the newest reading's conditions, and the latest prediction is
    then as if the capacitor had always run at them (``_as_if_always``); earlier predictions are unchanged.
    """
    model = _model_for(model_key)
    limits, planned = json.loads(limits_json), json.loads(planned_json)
    results = {}
    for device, readings in measurements.groupby("Cap_ID", sort=True):
        readings = readings.sort_values("Hours").reset_index(drop=True)
        own_limits = limits.get(str(device))
        if planned.get(str(device)):
            changed = conditions.with_planned(readings, planned[str(device)], own_limits)
            results[device] = (changed, _as_if_always(model, readings, changed, planned[str(device)], own_limits))
        else:
            results[device] = (readings, model.assess(readings, _measured(readings), own_limits))
    return results


def _as_if_always(model, readings: pd.DataFrame, changed: pd.DataFrame, planned: dict,
                  limits: dict | None) -> pd.DataFrame:
    """The assessment with planned conditions (``changed``: the readings with the newest reading's conditions
    replaced) as if the capacitor had always run at them: its whole life scales by the aging law, so with conditions
    that age it twice as fast its predicted end-of-life age halves (``conditions.as_if_always``). Earlier
    readings keep their predictions; without the temperatures that needs, the planned conditions hold from the
    latest reading on."""
    table = model.assess(changed, _measured(changed), limits, cap=False)
    ages = table["Hours"].to_numpy(dtype=float).copy()
    equivalent = conditions.equivalent_ages(readings, planned, limits)
    if equivalent is not None:
        ages[-1] = equivalent[-1]
        last = table.index[-1]
        if model.datasheet_prior and pd.notna(table.loc[last].get("RUL_median_h")) \
                and not table.loc[last, "End_of_life_reached"]:
            columns = ["RUL_low_h", "RUL_median_h", "RUL_high_h"]
            weighed = conditions.datasheet_anchor(readings, tuple(float(table.loc[last, column]) for column in columns),
                                                  ages[-1], planned, limits)
            for column, value in zip(columns, weighed):
                table.loc[last, column] = value
    return conditions.as_if_always(table, ages)


@st.cache_data(show_spinner=False, max_entries=16)
def _forecast_cached(readings: pd.DataFrame, remaining_h: float, limits_json: str, version: str,
                     model_key: str = BUILT_IN_KEY) -> pd.DataFrame:
    return _model_for(model_key).forecast(readings, remaining_h, _measured(readings), json.loads(limits_json))


@st.cache_data(show_spinner="Predicting with your conditions…", max_entries=16)
def _changed_history_cached(readings: pd.DataFrame, planned_json: str, limits_json: str,
                            version: str, model_key: str = BUILT_IN_KEY) -> pd.DataFrame:
    """At every reading from the third, the remaining life predicted had the capacitor always run at the planned
    conditions (each from the readings available then; see ``_as_if_always``)."""
    model, planned, limits = _model_for(model_key), json.loads(planned_json), json.loads(limits_json)
    rows = []
    for end in range(MIN_READINGS - 1, len(readings)):
        part = readings.iloc[:end + 1].reset_index(drop=True)
        changed = conditions.with_planned(part, planned, limits)
        rows.append(_as_if_always(model, part, changed, planned, limits).iloc[-1][
            ["Hours", "RUL_median_h", "RUL_low_h", "RUL_high_h"]])
    return pd.DataFrame(rows).reset_index(drop=True)


def _measured(readings: pd.DataFrame) -> tuple[str, ...]:
    """Parameters with a value in every reading (for one capacitor: the ones it was assessed with)."""
    return tuple(signal for signal in SIGNALS if signal in readings and readings[signal].notna().all())


def _assess(measurements: pd.DataFrame, limits: dict, planned: dict) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    return _assess_cached(measurements, json.dumps(limits, sort_keys=True), json.dumps(planned, sort_keys=True),
                          code_version(), _model_key())


def _device_limits(devices) -> dict:
    """Each capacitor's end-of-life limits: the defaults until a user changes them."""
    stored = st.session_state.setdefault(LIMITS_STATE, {})
    return {str(device): full_limits(_user_limits(stored.get(str(device)))) for device in devices}


AMBIENT_FROM_CORE = ("Not recorded in the data, but the core temperature is. The ambient it ran in is taken as the "
                     "core temperature less its ripple heating, so a value entered here moves the core temperature by "
                     "the difference.")
RATINGS_HELP = ("The capacitor's datasheet ratings, read from the file (Rated_Temp_C, Rated_V, Rated_Ripple_A, "
                "Rated_Life_h). They are set by the manufacturer, so they cannot be changed here. Below the rated "
                "temperature aging follows the Arrhenius law; with the ambient above it, the capacitor is outside its "
                "specification and ages a further 2× faster for every 3 °C over. The rated life anchors how fast the "
                "capacitor should age before its own drift shows it. 105 °C is used when no rated temperature is given.")


def _user_limits(limits: dict | None) -> dict:
    """Only the end-of-life limits a user set: the temperature law's settings run in the background."""
    return {key: value for key, value in (limits or {}).items() if key in EOL_LIMITS}


def _limit_inputs(device: str, measured: tuple[str, ...]) -> dict:
    """Six limit boxes for the selected capacitor; returns its limits."""
    stored = st.session_state.setdefault(LIMITS_STATE, {})
    current = full_limits(_user_limits(stored.get(device)))
    widget = lambda signal: f"caplife_six_limit_{device}_{signal}"

    def changed(signal):
        stored.setdefault(device, {})[LIMIT_KEYS[signal]] = _stored_limit(signal, st.session_state[widget(signal)])

    def reset():
        stored.pop(device, None)
        for signal in SIGNALS:
            st.session_state[widget(signal)] = _shown_limit(signal, EOL_LIMITS[LIMIT_KEYS[signal]])

    st.markdown(f"**End-of-life limits for {device}**",
                help="The failure boundary of each parameter for this capacitor's series, for example from its "
                     "datasheet tolerance. Health, end of life and every prediction on this page use these limits. "
                     "Capacitance, ESR and leakage are measured from the capacitor's first reading. Temperature is "
                     "handled in the background from the operating conditions: the Arrhenius law below the rated "
                     "temperature, and much faster aging above it.")
    for index, signal in enumerate(SIGNALS):
        if index % 3 == 0:  # one row of three at a time, so a phone stacks them in reading order
            columns = st.columns(3)
        label, step = LIMIT_INPUTS[signal]
        low, high = LIMIT_RANGES[LIMIT_KEYS[signal]]
        kwargs = {} if widget(signal) in st.session_state else {"value": _shown_limit(signal, current[LIMIT_KEYS[signal]])}
        columns[index % 3].number_input(
            label, min_value=_shown_limit(signal, low), max_value=_shown_limit(signal, high), step=step,
            format="%g", key=widget(signal), persist_state="session", on_change=changed, args=(signal,), disabled=signal not in measured,
            help=("Not measured for this capacitor." if signal not in measured else
                  f"Allowed: {_shown_limit(signal, low):g} to {_shown_limit(signal, high):g}, the range the model "
                  "was trained on."), **kwargs)
    st.button("Reset to defaults", on_click=reset, key=f"caplife_six_reset_{device}")
    return full_limits(_user_limits(stored.get(device)))


def _limit_boxes(limits: dict, measured: tuple[str, ...]) -> list[tuple[str, str, bool]]:
    """The six limit boxes as shown: label, value, and whether the parameter is measured."""
    return [(LIMIT_INPUTS[signal][0], f"{_shown_limit(signal, limits[LIMIT_KEYS[signal]]):,.2f}", signal in measured)
            for signal in SIGNALS]


PROBABLE_LIFE = "Probable Remaining Life (h)"  # the median remaining life
EOL_RANGE = "Predicted EOL, 80% Range"  # the 80% range of the age at end of life
FAILED = "Failed"  # the file records an actual failure age: out of service, so not planned for
LIMIT_MET = "Limit already met"  # no prediction to check: a limit was met by the latest reading


def _failure_check(actual: float | None, last: pd.Series) -> str:
    """Whether a capacitor's actual failure age fell inside the 80% range of its predicted failure age (as
    predicted at its latest reading), and if not, by how many hours it missed."""
    if actual is None or pd.isna(actual):
        return ""
    if bool(last["End_of_life_reached"]):
        return LIMIT_MET
    # Compared in whole hours, as the ages are shown: a failure on the shown edge of the range is inside it.
    low, high = round(last["Hours"] + last["RUL_low_h"]), round(last["Hours"] + last["RUL_high_h"])
    actual = round(actual)
    if actual > high:
        return f"Outside: {actual - high:,} h after"
    if actual < low:
        return f"Outside: {low - actual:,} h before"
    return "Inside"


def _fleet_table(results: dict, actual: dict | None = None, recorded: dict | None = None,
                 limits: dict | None = None) -> pd.DataFrame:
    """One row per capacitor. ``recorded`` holds the assessments with the recorded operating conditions, where
    they differ (planned conditions): an actual failure age is checked against those, not against a what-if."""
    rows = []
    for device, (_, assessment) in results.items():
        last = assessment.iloc[-1]
        recorded_last = (recorded or {}).get(device, (None, assessment))[1].iloc[-1]
        has_rul = "RUL_median_h" in assessment and pd.notna(last.get("RUL_median_h"))
        failed = bool(actual) and str(device) in actual  # the file records that it failed: no health left
        row = {
            "Capacitor": device,
            "Parameters": f"{len(_measured(results[device][0]))} of 6",
            "Latest Reading (h)": last["Hours"],
            "Overall Health (%)": 0 if failed else round(last["Overall_health_pct"]),
            "Limiting Indicator": last["Limiting_indicator"],
            "Status": FAILED if failed else _status(last["Overall_health_pct"],
                                                    bool(last["End_of_life_reached"]) or _past_end(last)),
            PROBABLE_LIFE: last["RUL_median_h"] if has_rul else np.nan,
            "Remaining Life, 80% Range (h)": (f"{last['RUL_low_h']:,.0f} – {last['RUL_high_h']:,.0f}"
                                              if has_rul else f"Needs {MIN_READINGS} readings"),
            "Predicted EOL Age (h)": _eol(last) if has_rul else np.nan,
            EOL_RANGE: (f"{_eol(last, 'low'):,.0f} – {_eol(last, 'high'):,.0f}"
                        if has_rul else ""),
        }
        if actual:  # the file records actual failure ages: check the predictions against them
            row["Actual Failure Age (h)"] = (f"{actual[str(device)]:,.0f}" if str(device) in actual
                                             else "")  # blank while it is still in service
            row["Actual Failure vs 80% Range"] = (_failure_check(actual.get(str(device)), recorded_last)
                                                  if has_rul and pd.notna(recorded_last.get("RUL_median_h")) else "")
        if "Sudden_failure_chance" in assessment:  # a trained model that learned sudden failures
            chance = last.get("Sudden_failure_chance", np.nan)
            row["Sudden Failure (%)"] = 100 * chance if has_rul and pd.notna(chance) else np.nan
        row.update(conditions.summary_columns(results[device][0], (limits or {}).get(str(device))))
        rows.append(row)
    frame = pd.DataFrame(rows)
    # Condition columns only when some capacitor has them.
    return frame.drop(columns=[column for column in (conditions.AMBIENT_COLUMN, conditions.RATED_TEMP_COLUMN,
                                                     "Voltage / Rated", "Ripple / Rated")
                               if frame[column].isna().all()])


# Mid-tone status colours that read on both the light and the dark theme.
SPARK_COLORS = {"good": "#2a9d8f", "watch": "#d4881a", "critical": "#d9544d", "end-of-life": "#d9544d"}


def _sparkline(hours: pd.Series, values: pd.Series, label: str, status: str = "good") -> str:
    """A small trend of one parameter, scaled to its own range, as an embedded SVG image.

    st.html strips inline <svg>, so the drawing is passed as an <img> data URI with its colour baked in.
    """
    x, y = hours.to_numpy(dtype=float), values.to_numpy(dtype=float)
    if len(x) < 2 or not np.isfinite(y).all():
        return ""
    width, height, pad = 240.0, 40.0, 4.0
    x_span = (x.max() - x.min()) or 1.0
    y_span = y.max() - y.min()
    xs = pad + (x - x.min()) / x_span * (width - 2 * pad)
    # A flat series is drawn through the middle rather than stretched from noise.
    ys = (np.full_like(y, height / 2) if y_span == 0
          else height - pad - (y - y.min()) / y_span * (height - 2 * pad))
    line = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, ys))
    area = f"{xs[0]:.1f},{height:.1f} {line} {xs[-1]:.1f},{height:.1f}"
    color = SPARK_COLORS.get(status, SPARK_COLORS["good"])
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}">'
           f'<polygon points="{area}" fill="{color}" fill-opacity="0.14"/>'
           f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2" '
           f'stroke-linejoin="round" stroke-linecap="round"/>'
           f'<circle cx="{xs[-1]:.1f}" cy="{ys[-1]:.1f}" r="2.8" fill="{color}"/></svg>')
    encoded = b64encode(svg.encode("utf-8")).decode("ascii")
    return (f'<img class="caplife-spark" src="data:image/svg+xml;base64,{encoded}" '
            f'alt="{escape(label)} trend over {len(x)} readings">')


def _health_card_data(readings: pd.DataFrame, assessment: pd.DataFrame, limits: dict | None = None) -> list[dict]:
    """One card per measured parameter: its latest value, change, health and limit (page and PDF report)."""
    baseline, latest, last = readings.iloc[0], readings.iloc[-1], assessment.iloc[-1]
    cards = []
    for signal in _measured(readings):
        health = float(last[f"{signal}_health_pct"])
        status = _status(health, health <= 0)
        value = latest[signal]
        if signal == "Pressure_Abs_kPa":
            change = f"{value - ATMOSPHERE_KPA:+,.1f} kPa above atmospheric"
        elif signal in ("Case_Expansion_um", "H2_Generated_mL_STP"):
            change = f"{value - baseline[signal]:+,.{DIGITS[signal]}f} {UNITS[signal]} since baseline"
        else:
            change = f"{100 * (value / baseline[signal] - 1):+.1f}% since baseline"
        # Health follows the worst level held so far; say so when the latest reading is better.
        held_used = float(limit_used(readings, limits)[signal].iloc[-1])
        if held_used > float(current_limit_used(readings, limits)[signal].iloc[-1]) + 0.05:
            worst = _value_at(signal, baseline, held_used, limits)
            change += f" · worst held {worst:,.{DIGITS[signal]}f} {UNITS[signal]}"
        cards.append({"label": INDICATOR_LABELS[signal], "status": status, "status_key": status.lower().replace(" ", "-"),
                      "value": f"{value:,.{DIGITS[signal]}f}", "unit": UNITS[signal], "change": change,
                      "health": health, "limit": _limit_text(signal, limits),
                      "hours": readings["Hours"].to_numpy(dtype=float),
                      "values": readings[signal].to_numpy(dtype=float)})
    return cards


def _health_cards(cards: list[dict]) -> None:
    html = []
    for card in cards:
        html.append(
            f'<div class="caplife-health-card" data-status="{escape(card["status_key"])}">'
            f'<div class="caplife-health-top"><span>{escape(card["label"])}</span>'
            f'<span class="caplife-health-chip">{escape(card["status"])}</span></div>'
            f'<div class="caplife-health-value">{card["value"]} <small>{card["unit"]}</small></div>'
            f'<div class="caplife-health-change">{escape(card["change"])}</div>'
            f'{_sparkline(pd.Series(card["hours"]), pd.Series(card["values"]), card["label"], card["status_key"])}'
            f'<div class="caplife-health-bar" role="img" aria-label="{card["health"]:.0f}% health remaining">'
            f'<span style="width:{card["health"]:.1f}%"></span></div>'
            f'<div class="caplife-health-foot"><span>{card["health"]:.0f}% health</span>'
            f'<span>Limit: {escape(card["limit"])}</span></div></div>'
        )
    st.html('<div class="caplife-health-grid">' + "".join(html) + "</div>")


def _chart_domain(values: pd.Series, limit: float, digits: int) -> tuple[float, float, str | None]:
    """Y-axis range that shows the data's own trend, and where the limit sits.

    The limit is drawn when it lies within 1.5 data spans of the readings; otherwise the axis
    fits the data and the returned direction ("above" or "below") says where the limit is.
    """
    low, high = float(values.min()), float(values.max())
    span = max(high - low, 0.05 * max(abs(high), abs(low)), 10.0 ** -digits)
    pad = 0.15 * span
    if limit > high and limit - high > 1.5 * span:
        return low - pad, high + pad, "above"
    if limit < low and low - limit > 1.5 * span:
        return low - pad, high + pad, "below"
    return min(low, limit) - pad, max(high, limit) + pad, None


ZOOM_HELP = (" Drag sideways across a chart to zoom in on those hours (again to zoom further). Double-click "
             "(double-tap) the chart, or use Reset zoom by its title, to show the full range again; both gestures "
             "work in full screen and on a phone.")
ZOOM_STATE = "caplife_six_zoom"  # per chart: the hours it is zoomed to, and the last drag and double-click seen


# The drag selection's name. It never changes: Streamlit tells charts apart by their key and selection names, so a
# new name would make the browser draw a new chart, and one in full screen would leave it.
_zoom_param = "zoom"


def _zoom_state(key: str) -> dict:
    return st.session_state.setdefault(ZOOM_STATE, {}).setdefault(key, {"hours": None, "picked": None,
                                                                        "reset": None})


def _zoom_hours(key: str) -> tuple[float, float] | None:
    """The hours a chart is zoomed to. A new drag across it zooms it there; a new double-click (or
    double-tap) on it, or Reset zoom by its title, shows the full range again. A click or tap changes
    nothing: on a phone a tap is how a point's values are read, and it must not undo the zoom."""
    own = _zoom_state(key)
    selection = (st.session_state.get(key) or {}).get("selection") or {}
    picked = (selection.get(_zoom_param) or {}).get("Hours")
    if picked and len(picked) == 2 and picked[1] > picked[0]:
        picked = (float(picked[0]), float(picked[1]))
        # The selection stays after a zoom, so only a new drag (other hours) zooms.
        if picked != own.get("picked"):
            own.update(hours=picked, picked=picked)
    reset = json.dumps(selection.get("reset"), sort_keys=True) if selection.get("reset") else None
    if reset and reset != own["reset"]:
        own.update(hours=None, reset=reset)
    elif not picked:
        own["picked"] = None  # the selection was cleared: dragging the same hours again zooms again
    return own["hours"]


def _reset_zoom(key: str) -> None:
    _zoom_state(key)["hours"] = None


def _zoom_layers(low: float, high: float, exact: bool = True) -> list[alt.Chart]:
    """The two bottom layers of a zoomable chart, over its whole width.

    The first carries the drag selection, so its box is drawn under everything else. The second is an
    invisible backdrop with the double-click selection: a double-click (or double-tap) anywhere on the
    chart takes the hours of what was hit (a line, band, point, or the backdrop itself) and each new one
    resets the zoom, also in full screen. The order matters: the first click of a double-click starts a
    zero-width box under the cursor, and if that box were on top the double-click would land on it,
    which has no hours, and be lost."""
    span = pd.DataFrame({"Hours": [low], "Hours_end": [high]})
    # The chart's own hours (exact when it has a set range, e.g. zoomed): without them, these layers would let
    # Vega widen the axis to start at 0.
    x = alt.X("Hours:Q", scale=alt.Scale(domain=[low, high], nice=False, zero=False) if exact else
              alt.Scale(zero=False))
    pick = alt.selection_point(name="reset", on="dblclick", fields=["Hours"], clear=False, toggle=False,
                               empty=False)
    return [
        alt.Chart(span).mark_point(opacity=0, size=0).encode(
            x=x, y=alt.value(0), tooltip=NO_TOOLTIP).add_params(_zoom_brush()),
        # 0.001, not 0: Vega does not pick fully transparent marks, so a double-click on an empty part of
        # the chart would hit nothing.
        alt.Chart(span).mark_rect(opacity=0.001).encode(
            x=x, x2="Hours_end:Q", y=alt.value(0), y2=alt.value(alt.expr("height")),
            tooltip=NO_TOOLTIP).add_params(pick),
    ]


def _zoom_brush() -> alt.Parameter:
    """Dragging across a chart selects hours to zoom it to.

    Every drag starts a new selection (the box is never moved or resized), so a zoomed chart can be zoomed
    again: after a zoom the selection spans the whole chart, and moving it would change nothing. The box is
    a dashed outline rather than a grey fill, so the selection kept after a zoom does not grey the chart."""
    return alt.selection_interval(
        name=_zoom_param, encodings=["x"], translate=False, zoom=False,
        mark=alt.BrushConfig(fill="#4c8fe0", fillOpacity=0, stroke="#4c8fe0", strokeOpacity=0.9, strokeWidth=1.5,
                             strokeDash=[5, 3]))


def _clipped(chart: alt.LayerChart, zoomed: bool = True) -> alt.LayerChart:
    """While zoomed, every mark is clipped to the plot, so the chart draws nothing outside its axes.
    Otherwise the chart is left as it is (labels at the edge may run past the plot)."""
    if not zoomed:
        return chart
    for layer in chart.layer:
        if isinstance(layer, alt.LayerChart):
            _clipped(layer, zoomed)
        elif isinstance(layer.mark, str):
            layer.mark = alt.MarkDef(type=layer.mark, clip=True)
        else:
            layer.mark.clip = True
    return chart


def _show_charts(charts: list[tuple[str, alt.Chart]], columns: int = 2) -> None:
    """Charts two per row, each under its caption, as the page shows them."""
    grid = st.columns(columns)
    for index, (caption, chart) in enumerate(charts):
        with grid[index % columns]:
            if caption:
                st.caption(caption)
            st.altair_chart(chart, width="stretch")


@st.fragment
def _zoomable(build, key: str, charts: list, index: int) -> None:
    """One chart that zooms on its own. A drag across it reruns only this fragment, so zooming is quick,
    and the chart keeps its key, so it stays open in full screen. While zoomed, Reset zoom sits right
    after the caption, outside the chart. ``build(hours)`` returns (caption, chart); the chart as shown is
    kept in ``charts[index]`` for the PDF report."""
    hours = _zoom_hours(key)
    restart_names()
    caption, chart = build(hours)
    charts[index] = (caption, chart)
    # The row above the chart is always there, zoomed or not: if it appeared only once zoomed, the chart would move
    # down one place on the page, the browser would draw it anew, and a chart in full screen would leave it.
    row = st.container(horizontal=True, vertical_alignment="center", gap="small", key=f"{key}_row")
    if caption:
        row.caption(caption, width="content")
    if hours:
        row.button("Reset zoom", icon=":material/zoom_out:", type="tertiary", key=f"{key}_reset",
                   on_click=_reset_zoom, args=(key,), help=f"Zoomed in on {hours[0]:,.0f} – {hours[1]:,.0f} h.")
    st.altair_chart(chart, width="stretch", on_select="rerun", selection_mode=[_zoom_param, "reset"], key=key)


def _show_zoomable(builders: list[tuple[str, object]], columns: int = 2) -> list[tuple[str, alt.Chart]]:
    """Charts two per row (or one), each zoomable on its own; returns them as shown."""
    charts: list = [None] * len(builders)
    grid = st.columns(columns)
    for index, (key, build) in enumerate(builders):
        with grid[index % columns]:
            _zoomable(build, key, charts, index)
    return charts


def _history_signals(readings: pd.DataFrame) -> list[str]:
    return [signal for signal in SIGNALS if signal in readings and readings[signal].notna().sum() >= 2]


def signal_charts(readings: pd.DataFrame, limits: dict | None = None, reference: bool = False,
                  alternative: pd.DataFrame | None = None, zoom_key: str | None = None
                  ) -> list[tuple[str, alt.Chart]]:
    """The history charts. With ``zoom_key``, each chart can be zoomed on its own by dragging across it."""
    if zoom_key is None:
        charts = signal_chart_specs(readings, limits, reference, alternative)
        _show_charts(charts)
        return charts
    build = lambda signal: lambda hours: signal_chart_specs(readings, limits, reference, alternative,
                                                            zoom={signal: hours}, brush=True, only=signal)[0]
    return _show_zoomable([(f"{zoom_key}_{signal}", build(signal)) for signal in _history_signals(readings)])


def signal_chart_specs(readings: pd.DataFrame, limits: dict | None = None, reference: bool = False,
                       alternative: pd.DataFrame | None = None, zoom: dict | None = None,
                       brush: bool = False, only: str | None = None) -> list[tuple[str, alt.Chart]]:
    """Each parameter's readings joined in time order, two charts per row, with its end-of-life limit.

    Parameters with fewer than two readings are skipped, and blank readings are left out of the
    line. ``reference`` labels the limit as the default reference limit (Analyze measurements).
    ``alternative`` is the estimated history had the capacitor always run at other conditions,
    drawn gold and dashed next to the measured readings. ``zoom`` maps a parameter to the hours its chart
    is zoomed to (the value axis then fits the points inside), and ``brush`` lets a drag select hours.
    """
    readings = readings.sort_values("Hours").reset_index(drop=True)
    baseline = readings.bfill().iloc[0]  # each parameter's first available reading
    charts = []
    for signal in _history_signals(readings):
        if only is not None and signal != only:
            continue
        hours = (zoom or {}).get(signal)
        x_scale = alt.Scale(domain=list(hours), nice=False) if hours else alt.Undefined
        inside = lambda frame: frame if not hours else frame.loc[frame["Hours"].between(*hours)]
        # Each point says what it is, then its age and value, like the other charts on the page.
        data = (readings[["Hours", signal]].rename(columns={signal: "value"})
                .assign(point="Recorded Condition")
                .dropna(subset=["value"]).reset_index(drop=True))
        other = None
        if alternative is not None and signal in alternative:
            other = (alternative[["Hours", signal]].rename(columns={signal: "value"})
                     .assign(point="Changed Condition").dropna(subset=["value"]))
        limit = _limit_value(signal, baseline, limits)
        shown = pd.concat([inside(data)["value"], *([inside(other)["value"]] if other is not None else [])]).dropna()
        if shown.empty:  # nothing inside the zoomed hours: fit the whole series
            shown = pd.concat([data["value"], *([other["value"]] if other is not None else [])])
        bottom, top, off_chart = _chart_domain(shown, limit, DIGITS[signal])
        scale = alt.Scale(domain=[bottom, top], zero=False, nice=False)
        value_title = f"{INDICATOR_LABELS[signal]} ({UNITS[signal]})"
        measured_tip = [alt.Tooltip("point:N", title="Point"), alt.Tooltip("Hours:Q", title="Age (h)", format=",.0f"),
                        alt.Tooltip("value:Q", title=value_title, format=HOVER_FORMAT[signal])]
        line = alt.Chart(data).mark_line(color=TEAL, strokeWidth=1.8, clip=True, point=alt.OverlayMarkDef(
            color=TEAL, size=30, filled=True)).encode(
            x=alt.X("Hours:Q", title="Hours", scale=x_scale), y=alt.Y("value:Q", title=UNITS[signal], scale=scale),
            tooltip=measured_tip)
        if off_chart is None:
            limit_row = pd.DataFrame({"limit": [limit], "label": [f"Your limit ({_limit_text(signal, limits)})"]})
            marker = alt.Chart(limit_row).mark_rule(color=ORANGE, strokeDash=[5, 4], clip=True).encode(
                y=alt.Y("limit:Q", scale=alt.Scale(domain=[bottom, top], nice=False)),
                tooltip=[alt.Tooltip("label:N", title="Point"),
                         alt.Tooltip("limit:Q", title=value_title, format=HOVER_FORMAT[signal])])
        else:
            # The limit is far outside the readings: say where it is instead of flattening the trend.
            label = f"Limit {limit:,.{DIGITS[signal]}f} {UNITS[signal]} {'↑' if off_chart == 'above' else '↓'}"
            # Placed on the left: rising curves start low there and falling ones start high,
            # so the note never covers the latest readings at the right.
            marker = alt.Chart(pd.DataFrame({"Hours": [hours[0] if hours else float(data["Hours"].min())],
                                             "value": [top if off_chart == "above" else bottom], "label": [label]})
                               ).mark_text(align="left", dx=4, baseline="top" if off_chart == "above" else "bottom",
                                           dy=4 if off_chart == "above" else -4, color=ORANGE, fontSize=11).encode(
                x=alt.X("Hours:Q", scale=x_scale), y=alt.Y("value:Q", scale=alt.Scale(domain=[bottom, top], nice=False)),
                text="label:N", tooltip=NO_TOOLTIP)
        kind = "default reference limit" if reference else "limit"
        layers = [line, marker]
        everything = pd.concat([data["Hours"], *([other["Hours"]] if other is not None else [])])
        if brush:  # at the bottom, so the double-click reset covers the whole chart
            layers[:0] = _zoom_layers(*(hours or (float(everything.min()), float(everything.max()))),
                                      exact=bool(hours))
        x = alt.X("Hours:Q", scale=x_scale)
        hovers = _hoverable(inside(data), x, alt.Y("value:Q", scale=scale), measured_tip, TEAL)
        if other is not None:
            other_tip = measured_tip  # Point (Changed Condition), age and value, like the measured points
            layers.append(alt.Chart(other).mark_line(
                color=GOLD, strokeWidth=2.2, strokeDash=[6, 3], clip=True,
                point=alt.OverlayMarkDef(color=GOLD, size=22, filled=True)).encode(
                x=x, y=alt.Y("value:Q", scale=scale), tooltip=other_tip))
            hovers += _hoverable(inside(other), x, alt.Y("value:Q", scale=scale), other_tip, GOLD)
        charts.append((f"**{INDICATOR_LABELS[signal]}** · {kind}: {_limit_text(signal, limits)}",
                       _clipped(alt.layer(*layers, *hovers).properties(height=260), bool(hours))))
    return charts


_signal_charts = signal_charts


def _forecast_charts(readings: pd.DataFrame, forecast: pd.DataFrame, last: pd.Series,
                     limits: dict | None = None, zoom: bool = False,
                     reference: tuple[pd.DataFrame, pd.Series] | None = None,
                     zoom_key: str | None = None) -> list[tuple[str, alt.Chart]]:
    """The forecast charts; with ``zoom_key``, each can be zoomed on its own by dragging across it."""
    if zoom_key is None:
        charts = _forecast_chart_specs(readings, forecast, last, limits, zoom, reference)
        _show_charts(charts)
        return charts
    build = lambda signal: lambda hours: _forecast_chart_specs(
        readings, forecast, last, limits, zoom, reference, picked={signal: hours}, brush=True, only=signal)[0]
    return _show_zoomable([(f"{zoom_key}_{signal}", build(signal)) for signal in _measured(readings)])


def _forecast_chart_specs(readings: pd.DataFrame, forecast: pd.DataFrame, last: pd.Series,
                          limits: dict | None = None, zoom: bool = False,
                          reference: tuple[pd.DataFrame, pd.Series] | None = None, picked: dict | None = None,
                          brush: bool = False, only: str | None = None) -> list[tuple[str, alt.Chart]]:
    """Each measured parameter from the first reading to the predicted end of life: the measured
    readings (solid) followed by the forecast path from the latest reading (dashed, with its range).

    ``reference`` is the forecast and assessment with the recorded operating conditions, drawn in purple
    on the same time axis when the user changed the conditions, so the effect on each parameter shows.
    ``picked`` maps a parameter to the hours its chart is zoomed to by a drag (``brush``).
    """
    baseline = readings.iloc[0]
    first, latest = float(readings["Hours"].min()), float(last["Hours"])
    end = latest + float(last["RUL_median_h"])
    eol_range = pd.DataFrame({"from": [latest + float(last["RUL_low_h"])], "to": [latest + float(last["RUL_high_h"])]})
    right = latest + float(last["RUL_high_h"])
    if reference is not None:
        right = max(right, latest + float(reference[1]["RUL_high_h"]))
    # Zoomed in, the chart shows the latest readings (a fifth of the width) and the forecast.
    left = max(first, latest - 0.25 * (right - latest)) if zoom else first
    charts = []
    for signal in _measured(readings):
        if only is not None and signal != only:
            continue
        lo, hi = (picked or {}).get(signal) or (left, right)
        hours_scale = alt.Scale(domain=[lo, hi], nice=False)
        x = alt.X("Hours:Q", title="Hours", scale=hours_scale)
        in_span = lambda frame: frame.loc[frame["Hours"].between(lo, hi)]
        data = forecast.loc[forecast["signal"].eq(signal)].reset_index(drop=True)
        measured = readings[["Hours", signal]].rename(columns={signal: "value"}).reset_index(drop=True)
        if zoom:  # keep one reading before the window so the line enters from the edge
            inside = measured["Hours"] >= left
            measured = measured.loc[inside | inside.shift(-1, fill_value=False)]
        limit = _limit_value(signal, baseline, limits)
        recorded_path = reference[0].loc[reference[0]["signal"].eq(signal)] if reference is not None else None
        fit = lambda pick: pd.concat([pick(measured)["value"], pick(data)["low"], pick(data)["high"]]
                                     + ([pick(recorded_path)[column] for column in ("low", "high")]
                                        if recorded_path is not None else [])).dropna()
        # The value axis fits what is inside the shown hours (the whole chart if nothing is).
        values = fit(in_span)
        if values.empty:
            values = fit(lambda frame: frame)
        bottom, top, off_chart = _chart_domain(values, limit, DIGITS[signal])
        if reference is not None:  # room along the bottom for the two end-of-life labels
            bottom -= 0.12 * (top - bottom)
        scale = alt.Scale(domain=[bottom, top], zero=False, nice=False)
        number = HOVER_FORMAT[signal]
        # Purple is the forecast with the recorded conditions; with changed conditions, theirs is gold.
        mine = GOLD if reference is not None else PURPLE
        eol_color = GOLD if reference is not None else PURPLE  # the end of life with the recorded conditions: purple
        window = alt.Chart(eol_range).mark_rect(color=eol_color, opacity=.14 if reference is not None else .16).encode(
            x=alt.X("from:Q", scale=hours_scale), x2="to:Q",
            tooltip=[alt.Tooltip("from:Q", title="End of life, 80% range from (h)", format=",.0f"),
                     alt.Tooltip("to:Q", title="to (h)", format=",.0f")])
        now = alt.Chart(pd.DataFrame({"Hours": [latest]})).mark_rule(color=DIVIDER, strokeWidth=3).encode(
            x=alt.X("Hours:Q", scale=hours_scale),
            tooltip=[alt.Tooltip("Hours:Q", title="Latest reading (h)", format=",.0f")])
        now_label = alt.Chart(pd.DataFrame({"Hours": [latest], "value": [top], "label": ["Latest reading"]})).mark_text(
            align="right", baseline="top", dx=-5, dy=4, color=DIVIDER, fontSize=11, fontWeight="bold").encode(
            x=alt.X("Hours:Q", scale=hours_scale), y=alt.Y("value:Q", scale=scale), text="label:N",
            tooltip=NO_TOOLTIP)
        measured_tip = [alt.Tooltip("Hours:Q", title="Age (h)", format=",.0f"),
                        alt.Tooltip("value:Q", title=f"Measured {INDICATOR_LABELS[signal]} ({UNITS[signal]})", format=number)]
        history = alt.Chart(measured).mark_line(color=TEAL, strokeWidth=1.8, clip=True, point=alt.OverlayMarkDef(
            color=TEAL, size=26, filled=True)).encode(
            x=x, y=alt.Y("value:Q", title=UNITS[signal], scale=scale), tooltip=measured_tip)
        y_value, y_median = alt.Y("value:Q", scale=scale), alt.Y("median:Q", scale=scale)
        # Without changed conditions the forecast is the one for the recorded conditions.
        data = data.assign(point="Prediction for Changed Conditions" if reference is not None
                           else "Prediction for Recorded Conditions")
        ahead_tip = [alt.Tooltip("point:N", title="Point"), alt.Tooltip("Hours:Q", title="Age (h)", format=",.0f"),
                     alt.Tooltip("median:Q", title=f"{INDICATOR_LABELS[signal]} ({UNITS[signal]})", format=number),
                     alt.Tooltip("low:Q", title=f"80% range from ({UNITS[signal]})", format=number),
                     alt.Tooltip("high:Q", title=f"80% range to ({UNITS[signal]})", format=number)]
        band = alt.Chart(data).mark_area(color=mine, opacity=.28).encode(
            x=x, y=alt.Y("low:Q", scale=scale), y2="high:Q", tooltip=NO_TOOLTIP)
        age = alt.Tooltip("Hours:Q", title="Age (h)", format=",.0f")
        start, ahead, final = data.iloc[[0]], data.iloc[1:], data.iloc[[-1]]
        at_eol = "at EOL for Changed Condition" if reference is not None else "at end of life"
        edges = pd.concat([final.assign(value=final["high"], edge=f"Top of the 80% range {at_eol}"),
                           final.assign(value=final["low"], edge=f"Bottom of the 80% range {at_eol}")])
        edge_tip = [alt.Tooltip("edge:N", title="Point"), age,
                    alt.Tooltip("value:Q", title=f"{INDICATOR_LABELS[signal]} ({UNITS[signal]})", format=number)]
        path = alt.layer(
            alt.Chart(data).mark_line(color=mine, strokeWidth=3, strokeDash=[7, 3]).encode(
                x=x, y=alt.Y("median:Q", scale=scale), tooltip=NO_TOOLTIP),
            alt.Chart(ahead).mark_point(color=mine, size=34, filled=True, opacity=1).encode(
                x=x, y=alt.Y("median:Q", scale=scale), tooltip=ahead_tip),
            # The ends of the range on the end-of-life line, with their values.
            alt.Chart(edges).mark_point(color=mine, size=30, filled=False, strokeWidth=2, opacity=1).encode(
                x=x, y=alt.Y("value:Q", scale=scale), tooltip=edge_tip),
        )
        # The latest reading is one point: the last measured reading, where every prediction starts. It is
        # drawn as a diamond and hovered as one point, not as three stacked ones.
        measured_last = float(measured.loc[measured["Hours"] == latest, "value"].dropna().iloc[-1]) \
            if (measured["Hours"] == latest).any() else float(start["median"].iloc[0])
        starts_from = float(start["median"].iloc[0])
        latest_point = pd.DataFrame({
            "Hours": [latest], "value": [measured_last], "start": [starts_from],
            "point": ["Latest reading · both predictions start here" if reference is not None
                      else "Latest reading · the prediction starts here"]})
        latest_point_tip = [alt.Tooltip("point:N", title="Point"), age,
                            alt.Tooltip("value:Q", title=f"Measured {INDICATOR_LABELS[signal]} ({UNITS[signal]})",
                                        format=number)]
        if not np.isclose(starts_from, measured_last, rtol=1e-4):  # health follows the worst level held
            latest_point_tip.append(alt.Tooltip("start:Q", title=f"Predictions start from ({UNITS[signal]})",
                                                format=number))
        latest_marker = alt.Chart(latest_point).mark_point(
            shape="diamond", size=120, filled=True, color=TEAL, stroke="white", strokeWidth=1.5, opacity=1).encode(
            x=x, y=y_value, tooltip=latest_point_tip)
        hovers = [*_hoverable(in_span(measured).loc[lambda f: f["Hours"] < latest], x, y_value, measured_tip, TEAL),
                  # The latest reading and the end of life sit on vertical lines: larger hover areas.
                  *_hoverable(latest_point, x, y_value, latest_point_tip, TEAL, on_line=True),
                  *_hoverable(ahead.iloc[:-1], x, y_median, ahead_tip, mine),
                  *_hoverable(ahead.iloc[-1:], x, y_median, ahead_tip, mine, on_line=True),
                  *_hoverable(edges, x, y_value, edge_tip, mine, on_line=True)]
        x_rule = alt.X("Hours:Q", scale=hours_scale)
        eol_tip = [alt.Tooltip("Hours:Q", title="EOL for Changed Condition (h)" if reference is not None
                               else "EOL for Recorded Condition (h)", format=",.0f")]
        latest_tip = [alt.Tooltip("Hours:Q", title="Latest reading (h)", format=",.0f")]
        eol = alt.Chart(pd.DataFrame({"Hours": [end]})).mark_rule(color=eol_color, strokeWidth=2.5).encode(
            x=x_rule, tooltip=eol_tip)
        hovers += [*_hoverable_rule(pd.DataFrame({"Hours": [latest]}), x_rule, latest_tip, DIVIDER),
                   *_hoverable_rule(pd.DataFrame({"Hours": [end]}), x_rule, eol_tip, eol_color)]
        layers = [window, now, now_label, band, history, path, eol, latest_marker]
        if reference is not None:
            before = reference[0].loc[reference[0]["signal"].eq(signal)].assign(
                point="Prediction for Recorded Conditions")
            recorded_tip = [alt.Tooltip("point:N", title="Point"),
                            alt.Tooltip("Hours:Q", title="Age (h)", format=",.0f"),
                            alt.Tooltip("median:Q", title=f"{INDICATOR_LABELS[signal]} ({UNITS[signal]})",
                                        format=number),
                            alt.Tooltip("low:Q", title=f"80% range from ({UNITS[signal]})", format=number),
                            alt.Tooltip("high:Q", title=f"80% range to ({UNITS[signal]})", format=number)]
            # The ends of its 80% range on its end-of-life line, like the changed forecast's.
            final_recorded = before.iloc[[-1]]
            recorded_edges = pd.concat([
                final_recorded.assign(value=final_recorded["high"], edge="Top of the 80% range at EOL for Recorded "
                                                                       "Condition"),
                final_recorded.assign(value=final_recorded["low"], edge="Bottom of the 80% range at EOL for Recorded "
                                                                      "Condition")])
            hovers += [*_hoverable(before.iloc[1:-1], x, y_median, recorded_tip, PURPLE),
                       *_hoverable(before.iloc[-1:], x, y_median, recorded_tip, PURPLE, on_line=True),
                       *_hoverable(recorded_edges, x, y_value, edge_tip, PURPLE, on_line=True)]
            recorded_eol_tip = [alt.Tooltip("Hours:Q", title="EOL for Recorded Condition (h)", format=",.0f")]
            hovers += _hoverable_rule(pd.DataFrame({"Hours": [latest + float(reference[1]["RUL_median_h"])]}),
                                      x_rule, recorded_eol_tip, PURPLE)
            recorded = reference[1]
            recorded_end = latest + float(recorded["RUL_median_h"])
            height = top - bottom
            ranges = {"Changed": (latest + float(last["RUL_low_h"]), end, latest + float(last["RUL_high_h"])),
                      "Recorded": (latest + float(recorded["RUL_low_h"]), recorded_end,
                                   latest + float(recorded["RUL_high_h"]))}
            layers = [
                # Each end of life's 80% range shaded in its colour (they blend where they overlap).
                *(alt.Chart(pd.DataFrame({"from": [low], "to": [high]})).mark_rect(
                    color=GOLD if name == "Changed" else PURPLE, opacity=.17 if name == "Changed" else .2).encode(
                    x=alt.X("from:Q", scale=hours_scale), x2="to:Q", tooltip=NO_TOOLTIP)
                  for name, (low, _, high) in ranges.items()),
                now, now_label,
                # The recorded forecast's 80% range, lighter than the changed one's.
                alt.Chart(before).mark_area(color=PURPLE, opacity=.2).encode(
                    x=x, y=alt.Y("low:Q", scale=scale), y2="high:Q", tooltip=NO_TOOLTIP),
                band, history,
                *_range_hover(ranges, hours_scale),  # above the band, below the lines and their points
                path, eol,
                # Points make the thin dotted line easy to hover.
                alt.Chart(before).mark_line(color=PURPLE, strokeWidth=2.2, strokeDash=[2, 3], clip=True).encode(
                    x=x, y=alt.Y("median:Q", scale=scale), tooltip=NO_TOOLTIP),
                # Its points after the latest reading (which is the shared diamond).
                alt.Chart(before.iloc[1:]).mark_point(color=PURPLE, size=26, filled=True, opacity=1).encode(
                    x=x, y=alt.Y("median:Q", scale=scale), tooltip=recorded_tip),
                alt.Chart(pd.DataFrame({"Hours": [recorded_end]})).mark_rule(
                    color=PURPLE, strokeWidth=2.5, strokeDash=[4, 3]).encode(x=x_rule, tooltip=recorded_eol_tip),
                alt.Chart(recorded_edges).mark_point(color=PURPLE, size=30, filled=False, strokeWidth=2,
                                                     opacity=1).encode(x=x, y=y_value, tooltip=edge_tip),
                latest_marker,  # on top of both forecasts' first points
                # Labels at the median lines, each on the outer side of its line and at its own height.
                *(alt.Chart(pd.DataFrame({"Hours": [when], "value": [bottom + lift * height], "label": [name]}))
                  .mark_text(align="left" if outer else "right", dx=4 if outer else -4, baseline="bottom",
                             fontSize=11, fontWeight="bold", color=colour)
                  .encode(x=alt.X("Hours:Q", scale=hours_scale), y=alt.Y("value:Q", scale=scale), text="label:N",
                          tooltip=NO_TOOLTIP)
                  for when, lift, name, colour, outer in (
                      (end, 0.02, "Changed", GOLD, end >= recorded_end),
                      (recorded_end, 0.08, "Recorded", PURPLE, recorded_end > end))),
            ]
        if off_chart is None:
            layers.append(alt.Chart(pd.DataFrame({"limit": [limit]})).mark_rule(color=ORANGE, strokeDash=[5, 4])
                          .encode(y=alt.Y("limit:Q", scale=scale),
                                  tooltip=[alt.Tooltip("limit:Q", title=f"Your limit ({UNITS[signal]})", format=number)]))
        else:
            label = f"Limit {limit:{number}} {UNITS[signal]} {'↑' if off_chart == 'above' else '↓'}"
            # At the right edge: the left one holds the "Latest reading" label when zoomed in.
            layers.append(alt.Chart(pd.DataFrame({"Hours": [hi], "value": [top if off_chart == "above" else bottom],
                                                  "label": [label]}))
                          .mark_text(align="right", dx=-4, baseline="top" if off_chart == "above" else "bottom",
                                     dy=4 if off_chart == "above" else -4, color=ORANGE, fontSize=11)
                          .encode(x=alt.X("Hours:Q", scale=hours_scale), y=alt.Y("value:Q", scale=scale),
                                  text="label:N", tooltip=NO_TOOLTIP))
        charts.append((f"**{INDICATOR_LABELS[signal]}** · limit: {_limit_text(signal, limits)}",
                       _clipped(alt.layer(*(_zoom_layers(lo, hi) if brush else []), *layers,
                                          *points_over_lines(hovers)).properties(height=260),
                                (picked or {}).get(signal) is not None)))
    return charts


def _range_hover(ranges: dict, hours_scale: alt.Scale) -> list:
    """Invisible hover areas over two end-of-life ranges: where only one covers the time, its details;
    where both do, both. ``ranges`` maps "Changed"/"Recorded" to (from, median, to) in hours."""
    names = {"Changed": "EOL for Changed Condition", "Recorded": "EOL for Recorded Condition"}
    (c_low, c_mid, c_high), (r_low, r_mid, r_high) = ranges["Changed"], ranges["Recorded"]
    edges = sorted({c_low, c_high, r_low, r_high})
    single, both = [], []
    for start, stop in zip(edges[:-1], edges[1:]):
        middle = (start + stop) / 2
        inside = [name for name, (low, _, high) in ranges.items() if low <= middle <= high]
        if len(inside) == 2:
            both.append({"from": start, "to": stop})
        elif inside:
            low, mid, high = ranges[inside[0]]
            single.append({"from": start, "to": stop, "which": names[inside[0]], "median": mid,
                           "range": f"{low:,.0f} – {high:,.0f}"})
    hour = lambda field, title: alt.Tooltip(f"{field}:Q", title=title, format=",.0f")
    layers = []
    if single:
        layers.append(alt.Chart(pd.DataFrame(single)).mark_rect(opacity=0.001).encode(
            x=alt.X("from:Q", scale=hours_scale), x2="to:Q",
            tooltip=[alt.Tooltip("which:N", title="Point"), hour("median", "Most Likely Failure Age (h)"),
                     alt.Tooltip("range:N", title="Probable Failure Age (h)")]))
    if both:
        frame = pd.DataFrame(both).assign(
            note="Both EOL 80% ranges cover this time", c_mid=c_mid, c_range=f"{c_low:,.0f} – {c_high:,.0f}",
            r_mid=r_mid, r_range=f"{r_low:,.0f} – {r_high:,.0f}")
        layers.append(alt.Chart(frame).mark_rect(opacity=0.001).encode(
            x=alt.X("from:Q", scale=hours_scale), x2="to:Q",
            tooltip=[alt.Tooltip("note:N", title="Point"),
                     hour("c_mid", "EOL for Changed Condition (h)"),
                     alt.Tooltip("c_range:N", title="Probable Failure Age, changed (h)"),
                     hour("r_mid", "EOL for Recorded Condition (h)"),
                     alt.Tooltip("r_range:N", title="Probable Failure Age, recorded (h)")]))
    return layers


def _first_to_limit(forecast: pd.DataFrame) -> str:
    """The parameter the forecast expects to reach its limit first (the highest share of its limit at the end)."""
    final = forecast.loc[forecast["Hours"].eq(forecast["Hours"].max())]
    return INDICATOR_LABELS[final.loc[final["fraction_median"].idxmax(), "signal"]]


def _end_of_life_message(assessment: pd.DataFrame) -> str:
    """Say when, and on which indicator, a limit was first met, not only at the latest reading."""
    last = assessment.iloc[-1]
    first = assessment.loc[assessment["End_of_life_reached"].astype(bool)].iloc[0]
    latest = f"{last['Hours']:,.0f} h ({last['Limiting_indicator']})"
    if float(first["Hours"]) < float(last["Hours"]):
        return (f"End-of-life limit first met at {first['Hours']:,.0f} h ({first['Limiting_indicator']}) "
                f"and still met at the latest reading, {latest}.")
    return f"End-of-life limit met at the latest reading, {latest}."


def _always_at_end_of_life(assessment: pd.DataFrame) -> bool:
    """True when every remaining-life prediction is 0 h, so a trend chart would be a flat line."""
    predicted = assessment.dropna(subset=["RUL_median_h"])
    return bool(len(predicted)) and bool((predicted["RUL_high_h"] == 0).all())


def _eol(row: pd.Series, part: str = "median") -> float:
    """The predicted end-of-life age (``part``: low, median or high): kept with changed conditions, where it can lie
    before the capacitor's age (it would already have failed), else the age plus the remaining life."""
    kept = row.get(f"EOL_{part}_h", np.nan)
    return float(kept) if pd.notna(kept) else float(row["Hours"] + row[f"RUL_{part}_h"])


def _past_end(row: pd.Series) -> bool:
    """Had it always run at changed conditions, the capacitor would already be past its end of life."""
    return pd.notna(row.get("EOL_median_h", np.nan)) and pd.notna(row.get("RUL_median_h")) and row["RUL_median_h"] <= 0


def _countdown(now: pd.Series) -> pd.DataFrame:
    """From the latest reading, remaining life falls one hour per hour: median and 80% range until zero."""
    latest, mid, low, high = (float(now[k]) for k in ("Hours", "RUL_median_h", "RUL_low_h", "RUL_high_h"))
    hours = np.linspace(latest, latest + high, 40)
    gone = hours - latest
    return pd.DataFrame({"Hours": hours, "median": np.clip(mid - gone, 0, None), "low": np.clip(low - gone, 0, None),
                         "high": np.clip(high - gone, 0, None)}).loc[lambda f: f["Hours"] <= latest + high]


def _with_range(frame: pd.DataFrame, low: str = "RUL_low_h", high: str = "RUL_high_h") -> pd.DataFrame:
    """Adds readable ranges for tooltips: "failure" (the 80% range of the age at failure: age plus the remaining
    life's range) and "range" (the remaining life's 80% range, never below zero), e.g. "4,640 – 5,497"."""
    ages = frame["Hours"].astype(float)
    return frame.assign(
        failure=[f"{age + a:,.0f} – {age + b:,.0f}" for age, a, b in zip(ages, frame[low], frame[high])],
        range=[f"{max(a, 0):,.0f} – {max(b, 0):,.0f}" for a, b in zip(frame[low], frame[high])])


# Every point on the remaining-life chart shows the same four lines.
LIFE_TIP = [alt.Tooltip("point:N", title="Point"), alt.Tooltip("Hours:Q", title="Current Age (h)", format=",.0f"),
            alt.Tooltip("failure:N", title="Probable Failure Age (h)"),
            alt.Tooltip("range:N", title="Remaining Useful Life (h)")]


def _rul_chart(assessment: pd.DataFrame, actual_eol: float | None, changed_now: pd.Series | None = None,
               changed_history: pd.DataFrame | None = None, hours: tuple[float, float] | None = None,
               brush: bool = False) -> alt.Chart:
    """Remaining life predicted at every reading (purple, from the readings available then), and from the
    latest reading a countdown to end of life with its 80% range and end-of-life range, like the parameter
    forecasts. ``assessment`` uses the recorded conditions; with changed ones, ``changed_history`` is the
    prediction at each reading had the capacitor run at them from then on, and ``changed_now`` the one at
    the latest reading (gold line, countdown and end of life). ``actual_eol``, when the file records it, is
    the age the capacitor actually failed at: a dotted vertical line saying whether it fell inside the 80%
    range of the predicted failure age (with the recorded conditions). ``hours`` zooms the chart to those ages (the
    remaining-life axis then fits what is inside), and ``brush`` lets a drag across it select them."""
    data = assessment.dropna(subset=["RUL_median_h"])
    recorded_now = data.iloc[-1]
    latest = float(recorded_now["Hours"])
    nows = {"Recorded": recorded_now, **({"Changed": changed_now} if changed_now is not None else {})}
    right = max(latest + float(now["RUL_high_h"]) for now in nows.values())
    if actual_eol is not None:
        right = max(right, actual_eol)
    first = min([float(data["Hours"].min()), *(_eol(now, "low") for now in nows.values())])
    hours_scale = alt.Scale(domain=list(hours) if hours else [first, right * 1.02], nice=False)
    # The top of the remaining-life axis: the highest range end shown (inside the zoomed hours, if any).
    shown = [data[["Hours", "RUL_high_h"]].rename(columns={"RUL_high_h": "high"}),
             *(_countdown(now)[["Hours", "high"]] for now in nows.values())]
    if changed_history is not None and changed_history["RUL_high_h"].notna().any():
        shown.append(changed_history[["Hours", "RUL_high_h"]].rename(columns={"RUL_high_h": "high"}))
    shown = pd.concat(shown).dropna()
    if hours and shown["Hours"].between(*hours).any():
        shown = shown.loc[shown["Hours"].between(*hours)]
    top = max(float(shown["high"].max()), 1.0) * 1.08
    # A little room below zero, so lines ending at zero are not drawn on the chart's edge.
    scale = alt.Scale(domain=[-0.05 * top, top], nice=False)
    x = alt.X("Hours:Q", title="Capacitor age (h)", scale=hours_scale)
    y = alt.Y("RUL_median_h:Q", title="Remaining useful life (h)", scale=scale,
              axis=alt.Axis(labelExpr="datum.value < 0 ? '' : format(datum.value, ',.0f')"))
    hour = lambda field, title: alt.Tooltip(f"{field}:Q", title=title, format=",.0f")
    changed = changed_now is not None
    colours = {"Recorded": PURPLE, "Changed": GOLD}

    layers, hovers = [], []
    ranges = {name: (_eol(now, "low"), _eol(now), _eol(now, "high")) for name, now in nows.items()}
    # End-of-life 80% ranges, shaded in their colour (purple: the recorded conditions).
    for name, (low, mid, high) in ranges.items():
        if bool(nows[name].get("End_of_life_reached", False)):
            continue  # a limit already met: no range left to shade
        layers.append(alt.Chart(pd.DataFrame({"from": [low], "to": [high], "median": [mid],
                                              "range": [f"{low:,.0f} – {high:,.0f}"]})).mark_rect(
            color=colours[name], opacity=.18 if changed else .16).encode(
            x=alt.X("from:Q", scale=hours_scale), x2="to:Q",
            tooltip=NO_TOOLTIP if changed else [hour("median", "Most Likely Failure Age (h)"),
                                                alt.Tooltip("range:N", title="Probable Failure Age (h)")]))
    if changed:
        layers += _range_hover(ranges, hours_scale)
    # Predictions made at past readings.
    data = _with_range(data)
    # Every point's tooltip: what the point is, its age, the 80% ranges of the failure age and remaining life.
    past_tip = LIFE_TIP
    data = data.assign(point="Prediction for Recorded Condition")
    if "End_of_life_reached" in data:  # readings at which a limit was already met: plain words, not 0 – 0
        met = data["End_of_life_reached"].astype(bool)
        data.loc[met, "point"] = "Limit Met at This Reading"
        data.loc[met, "failure"] = [f"{age:,.0f} (limit already met)" for age in data.loc[met, "Hours"]]
        data.loc[met, "range"] = "0 (limit already met)"
    layers += [
        alt.Chart(data).mark_area(color=PURPLE, opacity=.25).encode(
            x=x, y=alt.Y("RUL_low_h:Q", scale=scale), y2="RUL_high_h:Q", tooltip=NO_TOOLTIP),
        alt.Chart(data).mark_line(color=PURPLE, strokeWidth=2.2, point=alt.OverlayMarkDef(
            color=PURPLE, size=30, filled=True)).encode(x=x, y=y, tooltip=past_tip),
        alt.Chart(pd.DataFrame({"Hours": [latest]})).mark_rule(color=DIVIDER, strokeWidth=3).encode(
            x=alt.X("Hours:Q", scale=hours_scale), tooltip=[hour("Hours", "Latest reading (h)")]),
        alt.Chart(pd.DataFrame({"Hours": [latest], "value": [top], "label": ["Latest reading"]})).mark_text(
            align="right", baseline="top", dx=-5, dy=4, color=DIVIDER, fontSize=11, fontWeight="bold").encode(
            x=alt.X("Hours:Q", scale=hours_scale), y=alt.Y("value:Q", scale=scale), text="label:N",
            tooltip=NO_TOOLTIP),
    ]
    on_latest = data["Hours"] >= latest  # the prediction at the latest reading sits on its line
    hovers += _hoverable(data.loc[~on_latest], x, y, past_tip, PURPLE)
    hovers += _hoverable(data.loc[on_latest], x, y, past_tip, PURPLE, on_line=True)
    hovers += _hoverable_rule(pd.DataFrame({"Hours": [latest]}), alt.X("Hours:Q", scale=hours_scale),
                              [hour("Hours", "Latest reading (h)")], DIVIDER)
    if changed_history is not None and len(changed_history):
        gold = _with_range(changed_history.dropna(subset=["RUL_median_h"])).assign(
            point="Prediction for Changed Condition")
        gold_tip = past_tip
        layers += [
            alt.Chart(gold).mark_area(color=GOLD, opacity=.2).encode(
                x=x, y=alt.Y("RUL_low_h:Q", scale=scale), y2="RUL_high_h:Q", tooltip=NO_TOOLTIP),
            alt.Chart(gold).mark_line(color=GOLD, strokeWidth=2.4, strokeDash=[6, 3], point=alt.OverlayMarkDef(
                color=GOLD, size=30, filled=True)).encode(x=x, y=y, tooltip=gold_tip),
        ]
        gold_on_line = gold["Hours"] >= latest
        hovers += _hoverable(gold.loc[~gold_on_line], x, y, gold_tip, GOLD)
        hovers += _hoverable(gold.loc[gold_on_line], x, y, gold_tip, GOLD, on_line=True)
    # Countdowns from the latest reading to end of life.
    for name, now in nows.items():
        colour = colours[name]
        path = _countdown(now)
        recorded_line = name == "Recorded" and changed
        layers += [
            alt.Chart(path).mark_area(color=colour, opacity=.16 if recorded_line else .24).encode(
                x=x, y=alt.Y("low:Q", scale=scale), y2="high:Q", tooltip=NO_TOOLTIP),
            # The median line stops at its end of life instead of running along zero.
            alt.Chart(path.loc[path["Hours"] <= latest + float(now["RUL_median_h"])]
                      .pipe(lambda f: pd.concat([f, pd.DataFrame([{"Hours": latest + float(now["RUL_median_h"]),
                                                                   "median": 0.0}])])))
            .mark_line(color=colour, strokeWidth=2.2 if recorded_line else 3,
                                      strokeDash=[2, 3] if recorded_line else [7, 3]).encode(
                x=x, y=alt.Y("median:Q", scale=scale), tooltip=NO_TOOLTIP),
        ]
        end = ranges[name][1]
        end_title = ("Limit Met at (h)" if bool(now.get("End_of_life_reached", False))
                     else f"EOL for {name} Condition (h)")
        layers.append(alt.Chart(pd.DataFrame({"Hours": [end]})).mark_rule(
            color=colour, strokeWidth=2.5, strokeDash=[4, 3] if recorded_line else [1, 0]).encode(
            x=alt.X("Hours:Q", scale=hours_scale), tooltip=[hour("Hours", end_title)]))
        hovers += _hoverable_rule(pd.DataFrame({"Hours": [end]}), alt.X("Hours:Q", scale=hours_scale),
                                  [hour("Hours", end_title)], colour)
        # Points along the countdown, at 0%, 10%, ..., 100% of the predicted remaining life.
        mid, low, high = (float(now[k]) for k in ("RUL_median_h", "RUL_low_h", "RUL_high_h"))
        steps = mid * np.linspace(0, 1, 11)
        points = _with_range(pd.DataFrame({"Hours": latest + steps, "median": mid - steps, "low": low - steps,
                                           "high": high - steps}), "low", "high")
        conditions_name = f"{name} Conditions"
        points["point"] = [f"Latest reading · {conditions_name}"] + [f"Prediction for {name} Condition"] * 10
        point_tip = LIFE_TIP
        # The last point is the predicted end of life; from there the remaining life's range runs from zero (the
        # failure may already have come) to the end of the failure-age range.
        eol_point = _with_range(pd.DataFrame([{"Hours": ranges[name][1], "median": 0.0,
                                               "point": f"Most Likely EOL for {name} Condition",
                                               "low": low - mid, "high": high - mid}]), "low", "high")
        eol_tip = LIFE_TIP
        points = points.iloc[:-1]
        if bool(now.get("End_of_life_reached", False)):
            # A limit was already met at the latest reading: no countdown, and plain words instead of 0 – 0 ranges.
            points = points.iloc[:0]
            eol_point = eol_point.assign(point="Limit Met at Latest Reading",
                                         failure=f"{latest:,.0f} (limit already met)",
                                         range="0 (limit already met)")
        y_median = alt.Y("median:Q", scale=scale)
        layers += [alt.Chart(points).mark_point(color=colour, size=34, filled=True, opacity=1).encode(
                       x=x, y=y_median, tooltip=point_tip),
                   alt.Chart(eol_point).mark_point(color=colour, size=60, filled=True, opacity=1).encode(
                       x=x, y=y_median, tooltip=eol_tip)]
        hovers += _hoverable(points.iloc[1:], x, y_median, point_tip, colour)
        hovers += _hoverable(points.iloc[:1], x, y_median, point_tip, colour, on_line=True)
        hovers += _hoverable(eol_point, x, y_median, eol_tip, colour, on_line=True)
    if changed:  # labels near the top of the end-of-life lines, on their outer sides and at two heights
        recorded_end, changed_end = ranges["Recorded"][1], ranges["Changed"][1]
        for when, lift, name, outer in ((changed_end, 0.99, "Changed", changed_end >= recorded_end),
                                        (recorded_end, 0.92, "Recorded", recorded_end > changed_end)):
            layers.append(alt.Chart(pd.DataFrame({"Hours": [when], "value": [lift * top], "label": [name]})).mark_text(
                align="left" if outer else "right", dx=4 if outer else -4, baseline="top", fontSize=11,
                fontWeight="bold", color=colours[name]).encode(
                x=alt.X("Hours:Q", scale=hours_scale), y=alt.Y("value:Q", scale=scale), text="label:N",
                tooltip=NO_TOOLTIP))
    if actual_eol is not None:
        low, _, high = ranges["Recorded"]
        check = _failure_check(actual_eol, recorded_now)
        if check == LIMIT_MET:  # no remaining-life prediction was left to compare with the failure
            actual = pd.DataFrame({"Hours": [actual_eol], "point": ["Actual Failure"],
                                   "failure": [f"{latest:,.0f} (the latest reading)"],
                                   "result": ["Not checked: a limit was already met at the latest reading, so "
                                              "there was no remaining-life prediction to compare"]})
            failure_title = "Limit Met at (h)"
        else:
            actual = pd.DataFrame({"Hours": [actual_eol], "point": ["Actual Failure"],
                                   "failure": [f"{low:,.0f} – {high:,.0f}"],
                                   "result": ["Inside the 80% range" if check == "Inside" else
                                              check.replace("Outside: ", "Outside the 80% range, ") + " it"]})
            failure_title = "Probable Failure Age (h)"
        actual_tip = [alt.Tooltip("point:N", title="Point"), hour("Hours", "Actual Failure Age (h)"),
                      alt.Tooltip("failure:N", title=failure_title), alt.Tooltip("result:N", title="Result")]
        actual_x = alt.X("Hours:Q", scale=hours_scale)
        layers += [
            alt.Chart(actual).mark_rule(color=ACTUAL, strokeWidth=2.5, strokeDash=[3, 3]).encode(
                x=actual_x, tooltip=actual_tip),
            alt.Chart(actual.assign(value=0.84 * top, label="Actual failure")).mark_text(
                align="right", baseline="top", dx=-5, color=ACTUAL, fontSize=11, fontWeight="bold").encode(
                x=actual_x, y=alt.Y("value:Q", scale=scale), text="label:N", tooltip=NO_TOOLTIP),
        ]
        hovers += _hoverable_rule(actual, actual_x, actual_tip, ACTUAL)
    reset = _zoom_layers(*hours_scale.domain) if brush else []
    return _clipped(alt.layer(*reset, *layers, *points_over_lines(hovers)).properties(height=320), bool(hours))


# Labels for use mid-sentence: lower case except abbreviations (ESR, H₂).
INLINE_LABELS = {"Capacitance_uF": "capacitance", "ESR_ohm": "ESR", "Leakage_uA": "leakage current",
                 "Case_Expansion_um": "case expansion", "H2_Generated_mL_STP": "H₂ generated",
                 "Pressure_Abs_kPa": "internal pressure"}


def _names(signals) -> str:
    """'capacitance, ESR and leakage current' style list for use inside a sentence."""
    labels = [INLINE_LABELS[signal] for signal in signals]
    return labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]


def _model_card(measured: tuple[str, ...]) -> None:
    meta = _model().metadata
    key = subset_key(measured)
    neural = meta["test_metrics_by_subset"][key]
    trend = meta["trend_baseline_by_subset"].get(key)
    full = meta["test_metrics_by_subset"][subset_key(SIGNALS)]
    fleets = meta["fleets"]
    st.markdown(
        f"- **Network:** a GRU (recurrent neural network) reads up to the last {meta['window']} readings. Each "
        "indicator enters as the fraction of its limit already used, with a flag saying whether it was measured "
        "and the limit it is measured against. Temperature and voltage act through the **Arrhenius equation** "
        "exp(Eₐ/k_B (1/T_ref − 1/T)) at the recorded core temperature T (kelvin), separately for the two ways "
        "life ends. **Wear-out** (capacitance, ESR or leakage reaching its limit) runs on an aging clock: each real "
        "hour counts as the wear-out Arrhenius factor relative to a 105 °C core (activation energy 0.72 eV: life "
        "doubles every 10 °C cooler, as datasheets state), times (V/V_rated)², times 4,000 h over the datasheet "
        "rated life (when given), and, with the ambient above the capacitor's rated temperature (105 °C if not "
        "given), a further 2× for every 3 °C over it (about 1.26× per °C). **Gas** (H₂, internal pressure or case "
        "expansion reaching its limit) runs on a gas clock at the same Arrhenius factor and rated-life scaling, "
        "times V/V_rated. One part of the network predicts the remaining time to the wear-out limits on the aging "
        "clock, and it does not read the gas clock, so the conditions ahead cannot change it; another predicts the "
        "remaining time to the gas limits on the gas clock. Each is divided by its clock's rate at the latest "
        "conditions (taken to continue) and remaining life is whichever comes first (10th, 50th and 90th "
        "percentiles). Below the rated temperature, a temperature change therefore changes remaining life by exactly "
        "the Arrhenius factor, whichever way the life ends. On top, total life is capped at an age limit of about "
        "15 years (80% range 14–16 years), as manufacturers cap their life formulas: however cool and lightly "
        "loaded, the seal and electrolyte do not last for ever. Without a recorded temperature, both clocks are "
        "real hours. With planned conditions and a rated life in the file, the end-of-life age is also weighed "
        "with the datasheet's own figure (1.0–1.15× the rated life on its endurance test, carried to the planned "
        "conditions by the same law), by how far the temperature moves from the recorded conditions and from the "
        "datasheet test: a capacitor's own activation energy differs from the law's, so the readings count for "
        "more near the recorded conditions and the datasheet near its test. During training, indicators and conditions were hidden at "
        "random, so the same network predicts from any combination of them.\n"
        f"- **Training data:** {fleets['train']['capacitors']:,} simulated capacitors "
        f"({fleets['train']['predictions']:,} prediction points) from a physics-inspired simulator: "
        "wear-out (electrolyte loss), whose rate follows the Arrhenius equation in kelvin relative to a 105 °C "
        "core (activation energy drawn per capacitor, 0.6–0.85 eV) and the square of applied over rated voltage, "
        "anchored on each capacitor's datasheet rated life (1,000–15,000 h series; on the datasheet endurance "
        "test, at the rated temperature, voltage and ripple current, each lasts 1.0–1.15 times its rated life), "
        "lowers capacitance and raises ESR and leakage; ripple current heats the core (less at higher operating "
        "frequencies, where ESR is lower), and half of the capacitors change operating conditions part-way "
        "through life; the leakage current generates hydrogen by Faraday's law, at a rate that follows the same "
        "Arrhenius factor; retained hydrogen raises internal pressure and bulges the case. "
        "Coefficients are illustrative, not fitted to a real capacitor series.\n"
        "- **End of life:** the first parameter to reach the limit you set. Defaults: capacitance loss "
        f"{EOL_LIMITS['capacitance_loss_pct']:.0f}%, ESR {EOL_LIMITS['esr_ratio']:g}× initial, leakage "
        f"{EOL_LIMITS['leakage_ratio']:g}× initial, case expansion {EOL_LIMITS['expansion_um']:g} µm, H₂ generated "
        f"{EOL_LIMITS['h2_ml']:g} mL, internal pressure {EOL_LIMITS['pressure_abs_kpa']:g} kPa (vent). The networks "
        "were trained on simulated capacitors with limits drawn at random from the ranges the limit boxes allow "
        "(30% kept the defaults), so they predict the time to the limits you set. The default expansion and H₂ "
        "limits are the levels at "
        "which a typical simulated capacitor reaches the vent pressure.\n"
        f"- **80% range:** calibrated on {fleets['calibration']['capacitors']:,} further simulated capacitors "
        "(conformalized quantile regression), separately for every combination of measured parameters, so it "
        "widens when fewer parameters are available.\n"
        "- **Parameter trends:** a second GRU reads the same inputs and forecasts each parameter at 10%, 20%, ..., "
        "100% of the predicted remaining life, as a median path that never improves (aging damage does not heal) "
        "and an 80% range calibrated on the same capacitors. It learned from the simulated capacitors' true "
        "paths to end of life."
    )
    st.markdown(f"**Test on {fleets['test']['capacitors']:,} simulated capacitors the model never saw**, with the "
                f"default limits ({neural['predictions']:,} predictions), using {_names(measured)}")

    def row(method, metrics):
        return {"Method": method, "Typical error (h)": metrics["median_absolute_error_h"],
                "Typical relative error": metrics.get("median_relative_error"),
                "True RUL inside 80% range": metrics.get("interval_coverage"),
                "Typical 80% range width (h)": metrics.get("median_interval_width_h")}

    rows = [row("Neural network (GRU), these parameters, with operating conditions", neural)]
    bare = meta.get("test_metrics_by_subset_without_conditions", {}).get(key)
    if bare:
        rows.append(row("Neural network (GRU), these parameters, without operating conditions", bare))
    custom = meta.get("test_metrics_by_subset_custom_limits", {}).get(key)
    if custom:
        rows.append(row("Neural network (GRU), these parameters, random limits", custom))
    if key != subset_key(SIGNALS):
        rows.append(row("Neural network (GRU), all six parameters", full))
    if trend:
        rows.append(row("Trend line to nearest limit, these parameters", trend))
    table(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Typical error (h)": st.column_config.NumberColumn(format="%.0f"),
        "Typical relative error": st.column_config.NumberColumn(format="percent"),
        "True RUL inside 80% range": st.column_config.NumberColumn(format="percent"),
        "Typical 80% range width (h)": st.column_config.NumberColumn(format="%.0f"),
    })
    st.caption("Typical error is the median absolute difference between predicted and true remaining life. "
               f"The random-limits row is a further {fleets.get('test_custom', {}).get('capacitors', 0):,} test "
               "capacitors, each with its own limits drawn from the allowed ranges. "
               "Retrain with `python -m caplife.six_rul`.")
    _real_capacitor_section()


def _real_capacitor_section() -> None:
    """How the built-in model did on real capacitors from public aging studies."""
    from caplife.real_capacitor_check import stored

    result = stored()
    st.markdown("**Test on real capacitors from public aging studies**")
    if result is None:
        st.markdown("Not yet tested with this version of the model. Run `python -m caplife.real_capacitor_check`.")
        return
    rows = [{"Study": study["study"], "Capacitors": study["crossed"],
             "End of life": f"capacitance loss {study['limit_pct']:g}%",
             "Typical true remaining life (h)": study["median_true_rul_h"],
             "Typical predicted remaining life (h)": study["median_predicted_rul_h"],
             "Typical relative error": study["median_relative_error"],
             "Trend line typical relative error": study["trend_median_relative_error"],
             "True RUL inside 80% range": study["interval_coverage"]} for study in result["studies"]]
    table(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Capacitors": st.column_config.NumberColumn(help="Capacitors that reached the limit during the study."),
        "End of life": st.column_config.TextColumn(
            help="Chosen so most capacitors in the study reached it. Only capacitance (and ESR in NASA ES14) was "
                 "measured; no operating conditions were given to the model."),
        "Typical true remaining life (h)": st.column_config.NumberColumn(format="%.0f"),
        "Typical predicted remaining life (h)": st.column_config.NumberColumn(format="%.0f"),
        "Typical relative error": st.column_config.NumberColumn(
            format="percent", help="Median of |predicted − true| ÷ true remaining life, over every reading taken "
                                   "before the capacitor reached the limit."),
        "Trend line typical relative error": st.column_config.NumberColumn(
            format="percent", help="The same for a straight line through the last three readings, extended to the "
                                   "limit."),
        "True RUL inside 80% range": st.column_config.NumberColumn(format="percent"),
    })
    st.markdown(
        "**The built-in model is not reliable on these real capacitors.** In the two fast overstress tests "
        "(NASA EOS-2 and PoFINN), real capacitors lost capacitance within tens to a few hundred hours, faster "
        "than any simulated capacitor, whose lives are tied to datasheets of 1,000 h and more, and the model "
        "predicted several times too long. In the slow NASA ES14 test, it predicted too short. The true remaining "
        "life was rarely inside the 80% range. To get reliable forecasts for your "
        "capacitors, train the model on Train The AI with readings and failures from the same capacitor type and "
        "conditions. Its test then shows how well it does on them.")


def _trained_card(info: dict) -> None:
    """The trained model's own story: what it learned from and how it did on capacitors it never saw."""
    st.markdown(
        f"- **What it is:** the built-in AI, trained further on Train The AI with {info.get('trained_on', 'your data')}. "
        "It has the same two networks, so every feature here works with it: any of the six parameters, your "
        "limits, operating conditions and each parameter's path to end of life."
        + (" It also learned how likely a sudden failure (open circuit, short, vent) is." if info.get("sudden") else "")
        + f"\n- **Endpoint in its data:** {info.get('endpoint', 'not recorded')}"
        + (f"\n- **Split:** {info['split']}" if info.get("split") else ""))
    scores = info.get("scores", {})
    rows = [{"Model": name, "Average miss (h)": scores.get(key, {}).get("miss_h"),
             "Failures inside 80% range": scores.get(key, {}).get("inside")}
            for name, key in (("This trained model", "trained"), ("Built-in model", "built_in"),
                              ("Average lifetime only", "average"))]
    st.markdown("**Test on capacitors it never saw**")
    table(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "Failures inside 80% range": st.column_config.NumberColumn(format="percent")})
    st.markdown("**What its data tested**\n\n" + "\n".join(f"- **{what}:** {value}"
                                                           for what, value in info.get("tested", [])))
    st.caption("Answers about conditions, limits or parameters outside these come from what the AI knew before "
               "training on that data.")


def _parameter_note(measured: tuple[str, ...], trained: dict | None = None) -> str:
    missing = [signal for signal in SIGNALS if signal not in measured]
    if trained:
        miss = trained["scores"]["trained"]["miss_h"]
        return (f"Using {len(measured)} of 6 parameters: {_names(measured)} (not in the data: {_names(missing)}). "
                f"“{trained['name']}” was tested with {', '.join(trained['parameter_names'])}"
                + (f" and missed by {miss:,.0f} h on average." if miss is not None else "."))
    accuracy = _model().metrics_for(measured)
    return (f"Using {len(measured)} of 6 parameters: {_names(measured)} "
            f"(not in the data: {_names(missing)}). Typical error with these on simulated capacitors: "
            f"{accuracy['median_absolute_error_h']:,.0f} h ({accuracy['median_relative_error']:.0%}).")


def _report(label, fleet, device, readings, assessment, measured, limits, all_limits, recorded, changed, forecast,
            measurements, view: PageView | None = None) -> MonitorReport:
    """Everything the downloads need; the data check is the readiness audit of the uploaded readings."""
    check = None
    try:
        from caplife.readiness import audit_measurement_readiness
        from caplife.real_data import assess_real_measurements
        check = audit_measurement_readiness(assess_real_measurements(measurements))["summary"]
    except (ValueError, KeyError):  # the data check is extra; the report is still useful without it
        pass
    return MonitorReport(source=label, fleet=fleet, device=device, readings=readings, assessment=assessment,
                         measured=measured, limits=limits, all_limits=all_limits, recorded_conditions=recorded,
                         changed_conditions=changed, forecast=forecast, data_check=check, measurements=measurements,
                         accuracy=_model().metrics_for(measured), view=view)


def _device_conditions(devices) -> dict:
    """Operating conditions the user changed, per capacitor (only the changed values)."""
    stored = st.session_state.setdefault(CONDITIONS_STATE, {})
    return {str(device): dict(stored[str(device)]) for device in devices if stored.get(str(device))}


def _condition_inputs(device: str, recorded: pd.Series, effective: pd.Series, limits: dict | None = None
                      ) -> tuple[list[tuple[str, str, str | None]], list[tuple[str, str]]]:
    """Operating-condition boxes for the selected capacitor, filled with its latest recorded values (what it runs at),
    and its datasheet ratings from the file, which cannot be changed."""
    stored = st.session_state.setdefault(CONDITIONS_STATE, {})
    widget = lambda column: f"caplife_six_condition_{device}_{column}"

    def changed(column):
        value = st.session_state[widget(column)]
        own = stored.setdefault(device, {})
        if value is None or np.isclose(value, recorded.get(column, np.nan)):
            own.pop(column, None)
        else:
            own[column] = float(value)
        if not own:
            stored.pop(device, None)

    def reset():
        stored.pop(device, None)
        for column, *_ in conditions.PLANNED_INPUTS:
            # Set, not delete: a keyed widget keeps its last value when its state is only deleted.
            value = recorded.get(column, np.nan)
            st.session_state[widget(column)] = float(value) if np.isfinite(value) else None

    st.markdown(f"**Operating conditions for {device}**",
                help="Filled in with the latest conditions in the data. The model reads the conditions recorded "
                     "with every reading and assumes the latest ones continue. Change a value to see how remaining "
                     "life, end of life, overall health and the parameter forecasts would be had the capacitor always "
                     "run at those conditions: its whole life scales by the aging law, so with conditions that age it "
                     "twice as fast its predicted end-of-life age halves. The ratings come from the datasheet and "
                     "cannot be changed. Temperature "
                     "is handled in the background: below the rated temperature aging follows the Arrhenius law, "
                     "and above it the capacitor ages a further 2× faster for every 3 °C over (about 1.26× per °C).")
    own = stored.get(device, {})
    for index, (column, label, unit, step) in enumerate(conditions.PLANNED_INPUTS):
        if index % conditions.PLANNED_ROW == 0:  # one row at a time, so a phone stacks them in reading order
            columns = st.columns(conditions.PLANNED_ROW)
        value = own.get(column, recorded.get(column, np.nan))
        kwargs = {} if widget(column) in st.session_state else {"value": float(value) if np.isfinite(value) else None}
        seen = recorded.get(column, np.nan)
        columns[index % conditions.PLANNED_ROW].number_input(
            f"{label} ({unit})", min_value=0.0, step=step, format="%g", key=widget(column), persist_state="session", on_change=changed, args=(column,),
            placeholder="Not recorded",
            help=(f"Latest recorded: {seen:,.4g} {unit}." if np.isfinite(seen) else
                  AMBIENT_FROM_CORE if column == "Ambient_C" and np.isfinite(recorded.get("Core_C", np.nan)) else
                  "Not recorded in the data."),
            **kwargs)
    ratings = [f"{label.removeprefix('Rated ').capitalize()} {_rating_text(recorded, column, unit)}"
               for column, label, unit in conditions.RATING_INPUTS]
    st.caption("Datasheet ratings (fixed): " + " · ".join(ratings), help=RATINGS_HELP)
    row = st.container(horizontal=True, vertical_alignment="center")
    row.button("Reset to recorded conditions", on_click=reset, key=f"caplife_six_condition_reset_{device}",
               disabled=not own)
    badges = []
    if own:
        row.badge("Changed conditions in use", icon=":material/edit:", color="violet",
                  help="Every prediction on this page for this capacitor uses the conditions above.")
        badges.append(("violet", "Changed conditions in use"))
    elif not recorded.notna().any():
        row.badge("No conditions recorded", color="gray",
                  help="The model predicts from the parameters alone. Enter conditions above, or add Ambient_C, "
                       "Core_C, Voltage_V, Rated_V, Ripple_A, Rated_Ripple_A, Ripple_Hz, Rated_Temp_C and Rated_Life_h "
                       "columns to the file.")
        badges.append(("gray", "No conditions recorded"))
    for level, short, message in conditions.judgements(effective, limits):
        row.badge(short, color=BADGE_COLORS[level], help=message)
        badges.append((BADGE_COLORS[level], short))
    shown = lambda value: "Not recorded" if value is None or not np.isfinite(value) else f"{value:,.2f}"
    boxes = []
    for column, label, unit, _ in conditions.PLANNED_INPUTS:
        seen = recorded.get(column, np.nan)
        used = own.get(column, seen)
        boxes.append((f"{label} ({unit})", shown(used), shown(seen) if column in own else None))
    for column, label, unit in conditions.RATING_INPUTS:
        boxes.append((f"{label} ({unit})", _rating_text(recorded, column, unit).removesuffix(f" {unit}"), None))
    return boxes, badges


def _rating_text(recorded: pd.Series, column: str, unit: str) -> str:
    """A datasheet rating from the file, for display: 105 °C used for a missing rated temperature."""
    value = recorded.get(column, np.nan)
    if np.isfinite(value) and value > 0:
        return f"{value:,.4g} {unit}"
    return f"{conditions.RATED_TEMP_C:g} {unit} (assumed)" if column == "Rated_Temp_C" else "not in the file"


NO_MODEL = False  # "My trained model" is chosen but none can be used: the page shows no analysis


def _model_choice() -> dict | None | bool:
    """Which model the page uses: the chosen trained model's description, None for the built-in one, or
    ``NO_MODEL`` when "My trained model" is chosen but there is none to use (signed out, none saved, or saved by
    another version). Then the page says why and shows no analysis, rather than quietly using the built-in model."""
    from caplife import accounts
    from caplife.fine_tune import describe
    from caplife.storage import MODEL_KIND
    st.session_state[MODEL_KEY] = BUILT_IN_KEY
    choice = st.radio("Model", (BUILT_IN, MINE), horizontal=True, key="caplife_six_model_source",
                      persist_state="session",
                      help="Built-in: the AI that learned from simulated capacitors. My trained model: one you "
                           "trained on Train The AI and saved; every prediction on this page then comes from it, "
                           "with all the same features.")
    if choice == BUILT_IN:
        return None
    user = accounts.current_user()
    if user is None:
        st.info("Sign in (top right) to use the models you trained on Train The AI, or choose **Built-in model**.")
        return NO_MODEL
    data_store = accounts.store()
    if data_store is None:
        st.info("Saving is not set up on this deployment yet, so there are no trained models. Choose "
                "**Built-in model**.")
        return NO_MODEL
    saved = data_store.list(user["id"], MODEL_KIND)
    if saved.empty:
        st.info("You have no trained models yet. Train one on **Train The AI** and save it once it passes its test, "
                "or choose **Built-in model**.")
        return NO_MODEL
    timezone = accounts.viewer_timezone()
    labels = {int(row.id): f"{row.name} · {accounts.local_time(row.created_at, timezone)}"
              for row in saved.itertuples(index=False)}
    names = {int(row.id): row.name for row in saved.itertuples(index=False)}
    chosen = int(st.selectbox("Trained model", list(labels), format_func=labels.get, key="caplife_six_model_id",
                              persist_state="session"))
    try:
        info = describe(accounts._load_cached(accounts.storage_url(), user["id"], chosen))
    except accounts.StorageError as error:
        st.error(str(error))
        return NO_MODEL
    if not info["usable"]:
        st.warning(f"“{names[chosen]}” was saved by a different version of CapLife. Train it again on Train The AI "
                   "to use it, or choose another model.")
        return NO_MODEL
    st.session_state[MODEL_KEY] = f"trained:{user['id']}:{chosen}"
    return {**info, "name": names[chosen]}


def render() -> None:
    st.header("Monitor and Predict",
              help="Upload measurement histories of capacitance, ESR, leakage current, case expansion, generated "
                   "hydrogen and internal pressure (any of them), optionally with operating conditions. CapLife "
                   "scores each parameter's health against its limit, and a neural network predicts remaining useful "
                   "life with an 80% range. Choose the built-in model, trained on simulated capacitors (its "
                   "forecasts were not reliable on real capacitors from public aging studies), or one you trained on Train The "
                   "AI.")
    loaded = _load()
    if loaded is None:
        return
    measurements, label = loaded
    actual = {}
    if ACTUAL_FAILURE in measurements:  # kept aside: it checks the predictions and is not a model input
        actual = measurements.groupby(measurements["Cap_ID"].astype(str))[ACTUAL_FAILURE].first().dropna().to_dict()
        measurements = measurements.drop(columns=ACTUAL_FAILURE)
    trained = _model_choice()
    if trained is NO_MODEL:
        return
    devices = sorted(measurements["Cap_ID"].astype(str).unique())
    all_limits = _device_limits(devices)
    planned = _device_conditions(devices)
    results = _assess(measurements, all_limits, planned)
    # Actual failure ages are checked against the predictions with the recorded conditions, not a what-if.
    recorded = _assess(measurements, all_limits, {}) if actual and any(planned.values()) else None
    fleet = _fleet_table(results, actual, recorded, all_limits)

    custom = [device for device in devices if all_limits[device] != full_limits()]
    st.subheader("Fleet overview",
                 help=f"{label}. Each capacitor is assessed against its own end-of-life limits and operating "
                      "conditions, set under Capacitor detail.")
    # Failed: an actual failure age in the file, or a latest reading that already meets a limit.
    out_of_service = fleet["Status"].isin([FAILED, END_OF_LIFE])
    shortest = fleet.loc[~out_of_service, PROBABLE_LIFE].min()
    failed = int(out_of_service.sum())
    fleet_metrics = [("Capacitors", f"{len(fleet)}"), ("Still Running", f"{len(fleet) - failed}"),
                     ("Failed", f"{failed}"), ("Shortest Life Left", _hours(shortest))]
    tips = {"Still Running": "Capacitors still in service: no actual failure age in the file and no end-of-life "
                             "limit met by the latest reading.",
            "Failed": "Capacitors that have already failed: an actual failure age in the file (column "
                      "Actual_failure_h), or a latest reading that already meets an end-of-life limit.",
            "Shortest Life Left": "The shortest predicted remaining life (median) among the capacitors still "
                                       "running."}
    checked = fleet.get("Actual Failure vs 80% Range", pd.Series(dtype=str))
    checked = checked.loc[checked.ne("") & checked.ne(LIMIT_MET)]
    if len(checked):
        fleet_metrics.append(("Inside 80% Range", f"{int(checked.eq('Inside').sum())} of {len(checked)}"))
        tips["Inside 80% Range"] = ("Capacitors whose actual failure age (from the file) fell inside the 80% range "
                                    "of their predicted failure age, predicted with the recorded operating conditions "
                                    "(not changed ones). An honest 80% range holds about 8 in 10.")
    cards = st.columns(len(fleet_metrics))
    for card, (name, value) in zip(cards, fleet_metrics):
        card.metric(name, value, help=tips.get(name))
    config = {"Capacitor": st.column_config.TextColumn(pinned=True),  # stays visible when swiping sideways on a phone
              PROBABLE_LIFE: st.column_config.NumberColumn(
                  format="%.0f", help="The most likely remaining life (median), from the latest reading."),
              "Predicted EOL Age (h)": st.column_config.NumberColumn(format="%.0f"),
              EOL_RANGE: st.column_config.TextColumn(
                  help="The 80% range of the age at which the capacitor reaches end of life: its latest reading "
                       "plus the remaining life's 80% range."),
              "Status": st.column_config.TextColumn(
                  help="Good, Watch or Critical by overall health; End of life once a limit is met. Failed: the "
                       "file gives an actual failure age, so the capacitor is out of service."),
              "Actual Failure Age (h)": st.column_config.TextColumn(
                  help="From the file's Actual_failure_h column; blank for capacitors still in service."),
              "Actual Failure vs 80% Range": st.column_config.TextColumn(
                  help="Whether the actual failure age fell inside the 80% range of the failure age predicted at "
                       "the latest reading, and if not, by how many hours it missed. An honest 80% range holds "
                       f"about 8 failures in 10. {LIMIT_MET}: a limit was already met by the latest reading, "
                       "so there is no prediction to check."),
              "Latest Reading (h)": st.column_config.NumberColumn(format="%.0f"),
              "Overall Health (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%"),
              conditions.AMBIENT_COLUMN: st.column_config.NumberColumn(
                  format="%.0f", help="The temperature of the air around the capacitor at its latest reading (your "
                                      "changed value, if any). Estimated from the core temperature where only that "
                                      "was recorded."),
              conditions.RATED_TEMP_COLUMN: st.column_config.NumberColumn(
                  format="%.0f", help="The highest ambient temperature the manufacturer rates the capacitor for, "
                                      "from its datasheet (the file's Rated_Temp_C; 105 °C where not given)."),
              "Voltage / Rated": st.column_config.NumberColumn(format="%.0f%%"),
              "Ripple / Rated": st.column_config.NumberColumn(format="%.0f%%"),
              "Sudden Failure (%)": st.column_config.NumberColumn(
                  format="%.0f", help="The chance that a sudden failure (open circuit, short, vent), rather than "
                                      "a parameter reaching its limit, ends the capacitor's life.")}
    table(fleet, hide_index=True, width="stretch", column_config=config)
    changed_notes = ([f"Custom limits: {', '.join(custom)}"] if custom else []) + \
        ([f"Changed operating conditions: {', '.join(planned)}"] if planned else [])
    fleet_note = ". ".join(changed_notes) + "." if changed_notes else None
    if fleet_note:
        st.caption(fleet_note)


    st.subheader("Capacitor detail")
    device = st.selectbox("Capacitor", list(results), key="caplife_six_device", persist_state="session")
    readings, assessment = results[device]
    original = measurements.loc[measurements["Cap_ID"].astype(str).eq(str(device))].sort_values("Hours")
    measured = _measured(readings)
    parameter_note = _parameter_note(measured, trained) if len(measured) < len(SIGNALS) else None
    if parameter_note:
        st.caption(parameter_note)
    with st.container(border=True):
        limits = _limit_inputs(str(device), measured)
    with st.container(border=True):
        condition_boxes, badges = _condition_inputs(str(device), conditions.latest(original),
                                                    conditions.latest(readings), limits)
    messages, metrics, metrics_note, sections = [], [], None, []

    def say(level: str, text: str) -> None:
        """A message on the page, kept for the PDF report too."""
        getattr(st, level)(text)
        messages.append((level, text))

    last = assessment.iloc[-1]
    original = original.reset_index(drop=True)
    recorded_assessment = _model().assess(original, measured, limits) if planned.get(str(device)) else None
    recorded_last = recorded_assessment.iloc[-1] if recorded_assessment is not None else None
    if recorded_last is not None and pd.isna(recorded_last.get("RUL_median_h")):
        recorded_last = None
    if str(device) in actual:
        say("info", f"**{device} failed at {actual[str(device)]:,.0f} h** (the file's actual failure age), so it is "
                    "out of service. Its predictions are shown to check them "
                    "against that age.")
    if bool(last["End_of_life_reached"]):
        say("error", _end_of_life_message(assessment))
    elif "RUL_median_h" not in assessment or pd.isna(last.get("RUL_median_h")):
        say("warning", f"Remaining life needs at least {MIN_READINGS} readings; this capacitor has {len(readings)}.")
    else:
        detail = f"Based on {len(readings)} readings up to {last['Hours']:,.0f} h."
        delta = None
        if recorded_last is not None:
            delta = f"{last['RUL_median_h'] - recorded_last['RUL_median_h']:+,.0f} h vs recorded conditions"
            detail += f" With the recorded conditions: {_hours(recorded_last['RUL_median_h'])}."
            factor = conditions.aging_rule_factor(conditions.latest(original), planned[str(device)], limits)
            equivalent = conditions.equivalent_ages(original, planned[str(device)], limits)
            if factor is not None and equivalent is not None:
                recorded_end = recorded_last["Hours"] + recorded_last["RUL_median_h"]
                changed_end = min(equivalent[-1] + recorded_last["RUL_median_h"] * factor, arrhenius.LIFE_LIMIT_H[1])
                detail += (f" As if it had always run at your conditions: by the aging law alone (Arrhenius on the "
                           f"core temperature, faster above the rated temperature, and the square of the voltage "
                           f"ratio) its whole life is {factor:.2f}× as long, so the predicted end-of-life age moves "
                           f"from {_hours(recorded_end)} to {_hours(changed_end)}"
                           + ("" if np.isclose(equivalent[-1], last["Hours"] * factor, rtol=1e-3) else
                              f" (its {last['Hours']:,.0f} h at the recorded conditions, which varied, count as "
                              f"{equivalent[-1]:,.0f} h at yours)")
                           + ", unless the 15-year age limit caps it.")
                rated = conditions.datasheet_life(original, planned[str(device)], limits)
                if rated is not None and abs(_eol(last) - changed_end) > 1:
                    life = conditions.latest(original).get("Rated_Life_h")
                    detail += (f" The datasheet gives {rated[0]:,.0f} – {rated[1]:,.0f} h at your conditions (1.0–1.15× "
                               f"its {life:,.0f} h rated life on its endurance test, moved by the same law). Weighed "
                               "with it, which counts for more the closer your conditions are to that test, the "
                               f"predicted end-of-life age is {_hours(_eol(last))}.")
                detail += f" Remaining life is that age less its {last['Hours']:,.0f} h."
        metrics = [("Remaining useful life", _hours(last["RUL_median_h"]), delta),
                   ("80% range", "0 h" if last["RUL_high_h"] <= 0 else
                    f"{_compact(last['RUL_low_h'])}–{_compact(last['RUL_high_h'])} h", None),
                   ("Predicted end-of-life age", _hours(_eol(last)), None),
                   ("Overall health", "<1%" if 0 < last["Overall_health_pct"] < 0.5
                    else f"{last['Overall_health_pct']:.0f}%", None)]
        metrics_note = detail
        if recorded_last is not None and _past_end(last):
            say("warning", f"**Had {device} always run at your conditions, it would have reached end of life at "
                           f"about {_hours(_eol(last))}** (80% range {_eol(last, 'low'):,.0f} – "
                           f"{_eol(last, 'high'):,.0f} h), before its present age of {last['Hours']:,.0f} h. "
                           "Remaining life and overall health are therefore 0.")
        if pd.notna(last.get("Sudden_failure_chance", np.nan)):
            detail += (f" Chance its life ends in a sudden failure (open circuit, short, vent) rather than at a limit: "
                       f"{last['Sudden_failure_chance']:.0%}.")
        coverage = ("about 80% of the time on simulated test capacitors, but rarely on real ones from public aging "
                    "studies (see About the model)" if not trained else
                    f"for {trained['scores']['trained']['inside']:.0%} of the failures on the test capacitors of "
                    f"“{trained['name']}”")
        helps = [detail, f"{last['RUL_low_h']:,.0f} – {last['RUL_high_h']:,.0f} h. The true remaining life fell "
                         f"inside this range {coverage}.", None,
                 "The share of the capacitor's whole life still ahead: remaining useful life ÷ predicted "
                 "end-of-life age. Like them, it changes with the operating conditions. The parameter cards below "
                 f"show how far each measured parameter has gone toward its limit (furthest: "
                 f"{last['Limiting_indicator']})."]
        for column, (name, value, change), tip in zip(st.columns(4), metrics, helps):
            column.metric(name, value, change, delta_color="normal", help=tip)
        used_now = limit_used(readings, limits)[list(measured)].iloc[-1]
        if used_now.max() >= 0.95:
            say("info", f"**{INDICATOR_LABELS[used_now.idxmax()]} is within 5% of your limit**, so end of life is "
                        "close and the 80% range is wider.")
        if bool(last.get("Outside_training_range")):
            beyond = "what the model was trained on" if trained else "the simulated training capacitors"
            say("warning", f"Some readings go beyond {beyond}, so this prediction is an extrapolation.")
        ambient_now, rated_now = (float(values[-1]) for values in rating_inputs(readings, limits))
        if np.isfinite(ambient_now) and ambient_now > rated_now:
            estimated = not np.isfinite(conditions.latest(readings).get("Ambient_C", np.nan))
            head, rest = conditions.ambient_above_rating(ambient_now, rated_now, estimated).split(". ", 1)
            say("warning", f"**{head}.** {rest} The prediction assumes the capacitor keeps working there, which no "
                           "manufacturer promises, and real capacitors this hot often fail suddenly: treat the "
                           "remaining life as a best case.")
    health_cards = _health_card_data(readings, assessment, limits)
    _health_cards(health_cards)

    history_title = "Parameter history" if len(measured) < len(SIGNALS) else "Six-parameter history"
    st.markdown(f"##### {history_title}",
                help="Each dot is one measured reading, joined in time order. Orange dashed line: your limit. "
                     "With changed operating conditions, the gold dashed line estimates the history had the "
                     "capacitor always run at them: each measured state moves to the hour it would have been "
                     "reached by the same aging law the predictions use (Arrhenius on the core temperature, the further "
                     "speed-up with the ambient above the rated temperature, and the square of the voltage ratio; gas "
                     "generation follows the same Arrhenius factor), and gas, pressure and expansion gains scale with how much faster gas "
                     "forms per unit of aging. Real capacitors follow these laws only approximately." + ZOOM_HELP)
    alternative = (conditions.alternative_history(original, planned[str(device)], limits)
                   if planned.get(str(device)) else None)
    notes = []
    if planned.get(str(device)):
        notes.append("Teal: measured. Gold dashed: estimated history had it always run at your conditions."
                     if alternative is not None else
                     "An estimated history at your conditions needs a recorded core or ambient temperature.")
        st.caption(notes[-1])
    sections.append(ChartSection(history_title, notes, _signal_charts(
        readings, limits, alternative=alternative, zoom_key=f"caplife_six_zoom_{device}_history")))
    has_rul = "RUL_median_h" in assessment and pd.notna(last.get("RUL_median_h"))
    forecast = None
    if has_rul and not bool(last["End_of_life_reached"]) and not _past_end(last):
        forecast = _forecast_cached(readings, float(last["RUL_median_h"]), json.dumps(limits, sort_keys=True),
                                    code_version(), _model_key())
        st.markdown(
            "##### Predicted parameter trends to end of life",
            help=f"Teal: the {len(readings)} measured readings up to {last['Hours']:,.0f} h (the thick line marked "
                 "Latest reading). Purple: the trend network's median forecast from there (dashed) and its 80% range "
                 f"(band). Purple line: the predicted end of life at {_eol(last):,.0f} h, "
                 f"with its 80% range shaded purple. Orange dashed line: your limit. {_first_to_limit(forecast)} is "
                 "expected to reach its limit first." + ZOOM_HELP)
        zoom = st.toggle("Zoom in on the forecast", key="caplife_six_forecast_zoom", persist_state="session",
                         help="Show the latest readings and the forecast instead of the whole history.")
        reference = None
        notes = ["Zoomed in on the forecast."] if zoom else []
        if recorded_last is not None:
            reference = (_forecast_cached(original, float(recorded_last["RUL_median_h"]),
                                          json.dumps(limits, sort_keys=True), code_version(), _model_key()),
                         recorded_last)
            note = ("Gold: forecast and end of life (shaded 80% range) with your changed operating "
                    "conditions. Purple dotted: with the recorded conditions, and its shaded range.")
            st.caption(note + " Hover a shaded range for its hours.")
            notes.append(note)
        sections.append(ChartSection("Predicted parameter trends to end of life", notes,
                                     _forecast_charts(readings, forecast, last, limits, zoom, reference,
                                                      zoom_key=f"caplife_six_zoom_{device}_forecast")))
    if assessment["RUL_median_h"].notna().any() if "RUL_median_h" in assessment else False:
        actual_eol = actual.get(str(device))  # from the file's Actual_failure_h column, when recorded
        changed = recorded_assessment is not None
        st.markdown("##### Remaining-life prediction over time",
                    help="Left of the Latest reading line: the remaining life predicted at each reading, from the "
                         "readings available then (purple, with its 80% range). Right of it: from the latest "
                         "reading, remaining life counts down one hour per hour to end of life; the shaded area at "
                         "the end is the end of life's 80% range."
                         + (" Purple: with the recorded conditions. Gold: as if the capacitor had always run at "
                            "your changed conditions; left of the line, each point is that prediction at that "
                            "reading. Its end of life is the purple one scaled by the aging law." if changed else "")
                         + ZOOM_HELP)
        notes = []
        if changed:
            notes.append("Purple: with the recorded conditions. Gold: with your changed conditions.")
            st.caption(notes[-1] + " Hover a shaded range for its hours.")
        if _always_at_end_of_life(assessment):
            notes.append("Every prediction is 0 h because an end-of-life limit was already met when the first "
                         "prediction could be made, so there is no remaining-life trend to plot.")
            st.info(notes[-1])
            sections.append(ChartSection("Remaining-life prediction over time", notes, [], columns=1))
        else:
            history = None
            if changed:
                history = _changed_history_cached(original, json.dumps(planned[str(device)], sort_keys=True),
                                                  json.dumps(limits, sort_keys=True), code_version(), _model_key())
            rul_assessment, rul_now = (recorded_assessment, last) if changed else (assessment, None)
            build = lambda hours: ("", _rul_chart(rul_assessment, actual_eol, rul_now, history, hours=hours, brush=True))
            charts = _show_zoomable([(f"caplife_six_zoom_{device}_rul", build)], columns=1)
            sections.append(ChartSection("Remaining-life prediction over time", notes, charts, columns=1))

    if trained:
        with st.expander(f"About “{trained['name']}” and how well it did on its test"):
            _trained_card(trained)
    else:
        with st.expander("About the model and how well it did on simulated and real capacitors"):
            _model_card(measured)

    st.subheader("Downloads", help="The PDF and Excel reports cover the fleet, the selected capacitor (limits, "
                                   "operating conditions, health, forecasts, remaining life) and a data check. They "
                                   "are built when you click.")
    view = PageView(source=label, fleet_metrics=fleet_metrics, fleet=fleet, fleet_note=fleet_note, device=str(device),
                    parameter_note=parameter_note, limits=_limit_boxes(limits, measured), conditions=condition_boxes,
                    badges=badges, messages=messages, metrics=metrics, metrics_note=metrics_note,
                    health_cards=health_cards, sections=sections,
                    model=f"{trained['name']} (trained on {trained.get('trained_on', 'your data')})" if trained
                    else "Built-in model", disclaimer=TRAINED_DISCLAIMER if trained else DISCLAIMER)
    st.session_state[REPORT_VIEW] = view  # the page as last shown, for the report (and tests)
    report = lambda: _report(label, fleet, str(device), readings, assessment, measured, limits, all_limits,
                             conditions.latest(original), planned.get(str(device), {}), forecast, measurements, view)
    stem = f"caplife_{str(device).replace(' ', '_')}"
    row = st.container(horizontal=True)
    row.download_button("Report (PDF)", lambda: pdf_bytes(report()), f"{stem}_report.pdf", mime="application/pdf",
                        type="primary", icon=":material/picture_as_pdf:", key="caplife_six_report_pdf")
    row.download_button("Report (Excel)", lambda: xlsx_bytes(report()), f"{stem}_report.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        icon=":material/table_view:", key="caplife_six_report_xlsx")
    row.download_button("Fleet summary (CSV)", fleet.to_csv(index=False), "caplife_fleet.csv", mime="text/csv",
                        icon=":material/download:", key="caplife_six_fleet_csv")
    row.download_button(f"{device} assessment (CSV)", readings.merge(assessment, on="Hours").to_csv(index=False),
                        f"{stem}_assessment.csv", mime="text/csv", icon=":material/download:",
                        key="caplife_six_device_csv")
