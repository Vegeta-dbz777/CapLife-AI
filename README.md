# CapLife AI

A browser app for aluminum electrolytic capacitors with three workspaces:

- **Monitor and Predict:** upload measurement histories (capacitance, ESR, leakage current, case expansion,
  generated hydrogen, internal pressure; any of them) with optional operating conditions. See each
  parameter's health against your own end-of-life limits, a neural network's remaining useful life with an
  80% range, the predicted trend of every parameter, the effect of different operating conditions, and
  download a PDF or Excel report.
- **Train The AI:** train a neural network on your own tested capacitors, check it on capacitors it never
  saw, and forecast the rest only if it passes.
- **My Data:** the datasets you saved (sign-in required).

> **Research release.** The Monitor and Predict networks learned from simulated capacitors; they demonstrate
> the method. On real capacitors from public aging studies (NASA EOS-2, PoFINN, NASA ES14) their forecasts
> were not reliable; Train The AI adapts them to your own capacitors. Not a maintenance or safety tool.

Open [CapLife AI](https://vegeta-dbz777-caplife-ai-app-qa5uh1.streamlit.app/) in a browser.

## Monitor and Predict

Choose **Monitor and Predict** in the sidebar and upload a CSV with `Cap_ID`, `Hours`
and any of `Capacitance_uF`, `ESR_ohm`, `Leakage_uA`, `Case_Expansion_um`,
`H2_Generated_mL_STP` and `Pressure_Abs_kPa`, or open a dataset saved to your account.
Operating conditions are
optional and recommended: `Ambient_C`, `Core_C`, `Voltage_V` (applied),
`Rated_V`, `Ripple_A`, `Rated_Ripple_A` and `Ripple_Hz` (the operating
frequency), recorded at each reading. The page scores each measured parameter's
health against its limit, and a GRU neural network predicts remaining useful
life with a calibrated 80% range at every reading, using only the readings
available at that time.

The network reads, with every reading, core and ambient temperature, applied
over rated voltage, ripple over rated ripple current and operating frequency,
each with a "recorded" flag. The latest conditions are taken to continue, so
the page can show remaining life under planned conditions ("Try different
operating conditions from now on").

Aging follows the datasheet life formulas capacitor makers publish, worked out
in the background with no settings to fill in. Each capacitor can carry its
datasheet **rated temperature** and **rated life** (optional `Rated_Temp_C` and
`Rated_Life_h` columns, or the boxes on the page): "105 °C, 5,000 h" means at
least 5,000 h in 105 °C air at rated voltage and rated ripple current.

- **Rated life:** it anchors how fast the capacitor should age before its own
  drift shows it. A part rated for twice the hours ages half as fast, and the
  hours count at the part's own rated temperature (3,000 h at 125 °C is far more
  than 3,000 h at 105 °C). Without it the model infers the series from the drift
  alone, and early predictions are wider.
- **Ambient at or below the rated temperature:** wear-out follows the Arrhenius
  law on the core temperature with activation energy 0.72 eV, which is the
  datasheets' "life doubles every 10 °C cooler" across 40–105 °C, times
  (V_rated/V)² for voltage below the rating (about 1.4× at 85% of the rating).
  Gas generation (H₂, internal pressure, case expansion) follows the same
  Arrhenius factor, times V/V_rated, so below the rating a temperature change
  scales remaining life by exactly the Arrhenius factor, whichever way the life
  ends.
- **Age limit:** however cool and lightly loaded, the seal and electrolyte do
  not last for ever, so total life is capped at about 15 years (80% range about
  12–18 years), as Chemi-Con caps its own life estimates at 15 years.
- **Ambient above the rated temperature:** the capacitor is outside its
  specification, and aging speeds up a further 2× for every 3 °C of ambient over
  the rating, worked out per degree (about 1.26× per °C: 3.2× at 110 °C, 10× at
  115 °C, 102× at 125 °C for a 105 °C part). Below the rating the rated
  temperature matters only through the rated life (the hours it is stated at).
  The
  page warns, with the speed-up, and treats the remaining life as a best case.

When the ambient is not recorded it is estimated as the core temperature less
its ripple heating; when the core is not recorded it is estimated as the
ambient plus ripple heating (5 K at the rated ripple current, growing with the
square of ripple over rated ripple, less at higher frequencies). The page also
judges the conditions: voltage above or near rating, ripple above or near
rating, ambient above or within 10 °C of the rated temperature, and conditions
outside the training range.

The network was trained with parameters and conditions hidden at random, and
each parameter carries a "measured" flag, so one model predicts from any
combination. The 80% range is calibrated separately for each of the 63
parameter combinations, on capacitors scored with all conditions, with
temperature and voltage but no rated life, and with no conditions,
so it widens when fewer parameters are available, and the page reports the test
accuracy for the combination in use.

The network was trained on 57,600 capacitors from a physics-inspired simulator
(`caplife/six_sim.py`, ambient 40–105 °C): wear-out (electrolyte loss) follows the
Arrhenius equation, AF = exp(Eₐ/k_B · (1/T_ref − 1/T)) with T in kelvin and
T_ref = 105 °C, times (V/V_rated)², and lowers capacitance and raises ESR and
leakage. Each simulated capacitor belongs to a series with a datasheet rated
life between 1,000 and 15,000 h, and is anchored on it: at the rated
temperature, rated voltage and rated ripple current about 9 in 10 outlast the
rated life (the datasheet endurance test) and the typical one lasts about 1.5
times as long. Seal aging comes on top, so cool, lightly loaded capacitors wear
out in roughly 12–24 years rather than the centuries the temperature law alone
would give. The simulated capacitors are 105 °C parts run at ambients up to
105 °C, so the above-rating speed-up never applies to them; the simulator and
the network's aging clock use the same law. Ripple current heats the core (less at
higher operating frequencies); half of the capacitors change operating conditions
part-way through life; leakage current, which rises with temperature by its own
Arrhenius law (reference 25 °C), generates hydrogen by Faraday's law, and retained
hydrogen raises internal pressure and bulges the case. End of life is the first
parameter to reach its limit; a few percent of capacitors end by gas (case
expansion, H₂ or pressure), mostly hot or high-leakage ones, the rest by wear-out.

Because the two mechanisms respond differently to temperature, the network has
two parts. One reads the readings on the wear-out aging clock (operating hours
weighted by the wear-out Arrhenius rate and voltage) and predicts the aging time
left to the capacitance, ESR and leakage limits; the other reads the gas clock
(hours weighted by leakage current) and predicts the time left to the gas limits.
Each is converted to operating hours at the latest (or planned) conditions, and
the remaining life is whichever comes first. A temperature change therefore
changes the wear-out part by exactly the Arrhenius factor. Users set the six limits for each
capacitor (a series' own tolerance); the defaults are capacitance loss of 20%,
ESR at 2× initial, leakage at 5× initial, case expansion of 52 µm, 6 mL of
generated H₂ and internal pressure at 250 kPa. Each training capacitor had
limits drawn at random from the ranges the app allows (30% kept the defaults),
and every limit is an input to the network, so it predicts the time to the
limits a user sets. On 2,000 further simulated capacitors with the default limits
(lives are long at the cooler temperatures, so errors are given in hours and as a share
of the true remaining life):

| Parameters | Typical error, with conditions | Without conditions | True RUL inside 80% range | Trend line |
|---|---|---|---|---|
| All six | 3,160 h (11%) | 3,354 h (12%) | 77% | 12,626 h |
| Capacitance, ESR, leakage | 4,118 h (14%) | 4,106 h (14%) | 79% | 15,660 h |
| Capacitance, ESR | 4,733 h (16%) | 4,620 h (16%) | 78% | 17,037 h |
| Capacitance only | 8,249 h (25%) | 7,464 h (23%) | 79% | 25,259 h |

With the default limits the 80% range comes out slightly narrow (75–81% across the
63 combinations with conditions recorded, 81–85% without), because it is calibrated
on capacitors with a mix of user limits.

A prediction is the remaining life if the latest conditions hold. Under steady
conditions it is typically within 8% (8.5% without conditions), and after a change in
conditions within 8% (12% without). Conditions also help early in a history (first
three predictions per capacitor: 18% vs 21%). A change nobody planned cannot be
foreseen: for readings before such a change, where the simulator redraws the
conditions at random (say from 40 °C to 100 °C ambient), the typical error is 72%,
against 28% without conditions, where the network hedges towards an average future.
Under a planned change, entered on the page, the network gets the size of the change
right (on 150 simulated capacitors with random new temperature, voltage and ripple,
a median change of 5×: slope 0.97 against the true change, typical error 9%); the
Arrhenius rule on its own had 11%. For a temperature change alone, the wear-out
part changes by the Arrhenius factor: for capacitors that end by wear-out, cooling
by 10, 20 and 30 °C gave 2.12×, 4.61× and 9.9× the remaining life (true: 2.12×,
4.62×, 10.1×), and warming by 10 °C gave 0.49× (true 0.49×).

On 2,000 more with random limits (half of them inspected again in the last 3% of
their life), the typical error with all six is 2,393 h (13%) and the 80% range held
the true value 80–83% of the time across all 63 combinations. Within 5% of a limit
the range is calibrated separately (Mondrian conformal prediction): it held the
true value 82% of the time, with a typical error of 682 h, and the page says
when a parameter is that close. A looser limit never shortens the predicted
remaining life.

A second network forecasts each parameter's path from the latest reading to the
predicted end of life, at 10% steps of the remaining life, as a median that never
improves and a calibrated 80% range. On the test capacitors its median is
typically within 0.4–2% of the limit halfway there and 1–4.5% at end of life, and
the range held the true path 80–83% of the time. The trend charts start at the
first reading: measured readings, then the forecast.

Aging damage is treated as lasting: health and end of life use the worst level a
parameter has held (three consecutive readings), and the network sees earlier
readings cleaned with their neighbours, so one faulty reading affects only its own
prediction. **Overall health** is the share of the capacitor's whole life still
ahead: remaining useful life ÷ (age + remaining useful life), 0% at end of life. It
therefore changes with the operating conditions, like remaining life and end of
life; before a remaining life can be predicted it is the lowest parameter health.
Status: Good above 70% health, Watch from 40%, Critical below.
These figures hold for the simulator only: the coefficients are illustrative.
On real capacitors from three public aging studies the built-in model was not
reliable: in the fast overstress tests real capacitors lost capacitance faster than
almost any simulated one; for PoFINN the forecasts came fairly close (69% inside the
80% range), but for NASA EOS-2 the model predicted several times too long; in the
slow NASA ES14 test it predicted too short. In EOS-2 and ES14 the true remaining
life was rarely inside the 80% range. Monitor and Predict shows the
numbers under *About the model*. Retrain with
`python -m caplife.six_rul --output artifacts/six_rul`, then rerun the real-capacitor
check with `python -m caplife.real_capacitor_check`.

**Reports.** Under Downloads, *Report (PDF)* is the page as you see it: the fleet overview, then the
selected capacitor with its end-of-life limits and operating conditions as entered in the boxes (changed values
next to the recorded ones), the stress badges, remaining-life figures, health cards and the page's own charts
(parameter history, predicted trends to end of life with the zoom as set, remaining life over time), exported
from the same charts with vl-convert. *Report (Excel)* has every table in full: fleet, the capacitor's history
and forecast, limits in the page's units, conditions, a data check and the measurements. Both are built when
the button is clicked (`caplife/monitor_report.py`).

## Train The AI

Choose **Train The AI** in the sidebar. Upload a measurement history (any
of the six indicators; the model uses the ones every capacitor with an outcome
has measured at least three times) and an outcome file with one row per tested capacitor (`Cap_ID`,
`Experiment_ID`, `Endpoint`, `Last_alive_h`, `Failure_by_h`; leave
`Failure_by_h` blank for capacitors still working when testing stopped).
Capacitors with readings but no outcome row are the ones to forecast.

The model learns from every reading from a capacitor's third onward (changes
since the first reading, recent rates and elapsed time), with each capacitor
counting equally; calibration and testing use one reading per capacitor, chosen
from its ID and readings, never its outcome. Forecasts are made at each
capacitor's latest reading, with a chart of how the forecast developed.
Where a measured parameter reaching its limit shows what ended a life (wear-out:
capacitance, ESR or leakage; gas: case expansion, H₂ or pressure), that part of the
network learns the failure age and the other part only that its own end was still ahead.

The page splits capacitors into training, calibration and test groups, by
experiment when there are at least three, otherwise by capacitor ID, never by
outcome. A small neural network learns from the training group, the
calibration group sets the width of an 80% range, and the test group scores it
alongside a log-linear model and an average-lifetime guess. Forecasts appear
only when the neural network passes every check on the test group:

- at least 3 observed test failures;
- its 80% range contains at least 70% of them;
- its average miss is no worse than predicting the average lifetime;
- at most 20% of still-working test capacitors get a range ending before their last check.

Forecasts use the tested model and range unchanged, and are withheld for
capacitors whose early readings lie more than 10% of the training range beyond
the training capacitors. The tests use a synthetic example (`caplife/rul_example.py`);
its results say nothing about real capacitors. The logic lives in `caplife/rul_workflow.py`.

## My Data: accounts and saved datasets (optional)

When sign-in and a database are configured in Streamlit secrets, visitors can
sign in with Google, save uploads to their account, reopen them on *Monitor and
Predict* and *Train The AI*, and manage or delete them on **My Data**.
Each user sees only their own datasets. Without these settings the app is a
public demo and stores nothing. Setup takes about 20 minutes:
[docs/accounts-and-storage.md](docs/accounts-and-storage.md).

**Train again.** A saved model keeps the files it was trained on and its limits and split.
Its *Train again* button in My Data opens Train The AI with that data and those settings
filled in (data choice *Train a saved model again*). Add newer measurement and outcome
files on top: new readings are added, and a capacitor in both outcome files takes its
outcome from the new one, for example one that was still working and has since failed.
The new model is tested afresh, and saving it can replace the old one. Models saved
before this feature cannot be trained again from My Data. The logic is in `caplife/retrain.py`.

## Measurement files

*Monitor and Predict* and *Train The AI* read CSV and
Excel (.xlsx) files: comma, semicolon or tab separated, with decimal points or
the decimal commas European Excel writes, in UTF-8 or Windows encoding. Common
column-name variations (`cap_id`, `Time (h)`, `Capacitance (uF)`, `ESR`,
`Pressure`...) are recognised, `n/a` and `-` count as missing, and rows without
a capacitor ID or time, with negative time, or repeating a reading are left out
with a note rather than rejecting the file. Time is read in hours unless the
column name says otherwise (a `Days` or `Weeks` column converts automatically),
and pressure is taken as absolute unless a capacitor's first reading is below
80 kPa, which is read as gauge pressure and converted. The page lists every
adjustment; no reading is invented.

## Run the app locally (Windows / macOS / Linux)

1. Install Python 3.11 or 3.12 (Python 3.13 may work depending on installed packages).
2. Extract this ZIP, then open a terminal inside the `CapLife_AI_Starter` folder.
3. Create a virtual environment (optional but recommended):

   ```bash
   python -m venv .venv
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   # macOS/Linux: source .venv/bin/activate
   ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Launch the interface:

   ```bash
   streamlit run app.py
   ```

6. Your browser should open the application, usually at `http://localhost:8501`.
   Open **Monitor and Predict** and upload your measurements (*Download CSV template*
   shows the columns), or **Train The AI** with your measurement and outcome files.

The trained models are bundled in `artifacts/six_rul/`; you do not need to train
anything to open the app.

## Share the app through Streamlit Community Cloud

1. Create a GitHub repository containing the project folder's **contents**,
   including `app.py`, `requirements.txt`, `caplife/`, `artifacts/`, and
   `sample_data/`. Avoid uploading confidential experiment data.
2. Open https://share.streamlit.io and link the repository.
3. Select entry point `app.py`, choose compatible Python version, and deploy.
4. Share the resulting `*.streamlit.app` address with others.

This ZIP does not deploy itself. Uploaded data are processed on the remote host;
review data ownership, storage, provider policies, and security before asking
external researchers to upload sensitive measurements. Streamlit Community
Cloud is suitable for a demonstrator, not automatically a secure production
scientific data service.

## Before scientific use

1. Obtain **real** accelerated life test (ALT) data with calibration records,
   device type/batch metadata, measured environmental/operating history, and
   actual end-of-life events or explicitly censored trajectories.
2. Define failure modes and application-specific EOL criteria, consistent with
   manufacturer specifications and intended operation.
3. Support different instrument protocols; ensure C/ESR/leakage comparisons
   are made at comparable conditions or corrected using validated models.
4. Use grouped and external validation by capacitor, batch, technology and
   stress regime. Evaluate generalization under changing/future conditions.
5. Handle censored lifetimes explicitly (Train The AI accepts right-censored
   capacitors that were still working when testing stopped).
6. Quantify and calibrate uncertainty; detect missing inputs, distribution
   shifts, and unsupported conditions and **abstain** when necessary.
7. Conduct scientific review before removing the demonstrator warning.

## Run the tests

Install the app and test dependencies, then run the suite from the repository root.
`requirements.txt` stays limited to what Streamlit Community Cloud needs.

```sh
pip install -r requirements-dev.txt
python -m pytest -q
```

GitHub runs the same tests on every pull request and every change to `main`
(`.github/workflows/tests.yml`), including the storage tests against PostgreSQL.

## File map

```text
app.py                         Streamlit interface: Home and the three workspaces
caplife/home_page.py           Home page
caplife/six_rul_page.py        Monitor and Predict page
caplife/six_rul.py             Six-parameter GRU models (remaining life and parameter trends)
caplife/six_sim.py             Physics-inspired six-parameter capacitor simulator (training data)
caplife/operating_conditions.py  Operating conditions: judgements, planned changes, estimated history
caplife/monitor_report.py      PDF and Excel reports for Monitor and Predict
caplife/chart_hover.py         Chart hover helpers
caplife/rul_page.py            Train The AI page
caplife/rul_workflow.py        Train, test and forecast remaining life on uploaded outcomes
caplife/accounts.py            Optional sign-in, save controls and My Data page
caplife/storage.py             Private per-user dataset storage (SQL)
caplife/file_reader.py         CSV / Excel reading with header aliases and unit handling
artifacts/six_rul/             Trained models and their test metrics
tests/                         Automated tests
requirements.txt               Deployed app dependencies
requirements-dev.txt           Adds test dependencies
```

Research code from earlier versions (public-data benchmarks, the first GRU demonstration) remains in
`caplife/` and `artifacts/` for reference; the app no longer shows it.
