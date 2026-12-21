# Which model answers /forecast

**LightGBM `D3_forecaster_deploy_v7` is what the project serves**, as it always
has. Since 2026-12-20 a second trained model can answer instead, chosen with one
environment variable, and the decision on 2026-12-21 was to leave it switched
off: the gain is small, the cost is more missed resistant isolates, and the
project was days from evaluation.

```bash
FORECAST_MODEL=           # unset, the default and what is deployed: LightGBM
FORECAST_MODEL=xgboost    # opt in to the tuned XGBoost from notebook 08
```

Nothing has to be installed or removed to move between them. The rest of this
document explains what the second model is, what it would gain and cost, and
what had to be built to make the switch safe — so the choice can be revisited
with evidence rather than redone from scratch.

Both are gradient-boosted trees over the same 14 features, trained on the same
prepared frame, with the same genome-grouped 80/20 split and the same seed.
Nothing else about the request changes: the same feature pipeline, the same
out-of-fold resistance-rate lookups, the same unknown-category handling and the
same evidence panel.

## Why there are two

Notebook 08 tuned nine model families on the complete cleaned export and
compared them on the test split. XGBoost came first on laboratory-measured
rows, which is the figure the project selects on, because those are the rows
where the label is a measurement rather than a computational call.

There are three LightGBM numbers in this project and they are easy to confuse,
so all of them are here. The **served** model is the untuned
`D3_forecaster_deploy_v7` the site has been answering with; notebook 08 also
**re-tuned** LightGBM, which is the like-for-like entry in its comparison. The
switch replaces the served model, so that is the column that matters, but the
re-tuned one is the fair test of the two libraries against each other.

| | LightGBM, served `D3_forecaster_deploy_v7` | LightGBM, re-tuned in notebook 08 | XGBoost `nb08_xgboost_tuned` |
|---|---|---|---|
| AUC, all test rows | 0.7737 | 0.7737 | 0.7740 |
| **AUC, laboratory rows** | 0.9081 | 0.9086 | **0.9108** |
| laboratory AUC 95% interval | — | — | 0.9073 – 0.9140 |
| very major error (missed resistant) | **8.63%** | 8.86% | 9.88% |
| major error (false resistant) | 60.82% | 60.33% | **58.14%** |
| laboratory very major error | not recorded | **4.86%** | 5.34% |
| laboratory major error | not recorded | 42.66% | **41.00%** |
| laboratory accuracy | not recorded | 70.03% | **70.97%** |
| serving threshold | 0.15 | 0.15 | 0.16 |
| trees | 499 | 336 | 652 of 702 |

Sources: the served column is `backend/trained_models/lgbm_metrics.json`, which
records no laboratory breakdown; the other two are rows of
`experiments/results/forecast_comparison/complete_tuned/comparison.csv`. The
laboratory subset is 129,633 of the 1,569,432 test rows.

The gain is real but small: **+0.0027 laboratory AUC** over the served model,
**+0.0022** over a re-tuned LightGBM. The paired genome bootstrap in notebook 08
puts XGBoost's lead at +0.0026 [0.0023, 0.0029] before tuning, so it is a real
ordering and not noise — it is simply a small one.

The cost is also real: XGBoost misses **1.25 percentage points more resistant
isolates** than the served model (9.88% against 8.63%). The protocol caps very
major error at 10%, so XGBoost sits inside the budget with 0.12 points to
spare, where the served LightGBM has 1.37.

In clinical terms a very major error is the dangerous one — calling a resistant
isolate susceptible means a drug that will not work. XGBoost buys a better
ranking and 2.7 points fewer false alarms by making slightly more of that
mistake. Either choice is defensible and both are inside the protocol.

**The project keeps LightGBM.** The decision, taken 2026-12-21, weighed
+0.0027 laboratory AUC against 1.25 percentage points more missed resistant
isolates and concluded the trade was not worth making days before the
evaluation, on a model that has been serving and measured all along. Switching
would also have meant renaming the forecaster across both sites' pages, which
is where the risk of a visible mistake actually lived — not in the model.

XGBoost stays available and tested, so the choice can be made later on evidence
instead of being rebuilt. Notebook 08 also records that the tuned **CNN** has
the lowest very major error of all nine models (8.5%) at lab AUC 0.9073, which
is the model to reach for if that single number is the priority.

## What had to be built for the swap

`LGBMResistancePredictor` asks only two things of the model object it holds:
`.predict(frame)` and the pandas category levels it was trained on. So
[`backend/ml_models/xgb_forecaster.py`](../backend/ml_models/xgb_forecaster.py)
provides both and everything else is untouched. Two differences between the
libraries had to be handled, and a third thing that is not a library difference
at all but was the real bug.

### 1. The category levels

A LightGBM model file carries its pandas category levels inside it, as
`Booster.pandas_categorical`, and `_load()` reads them from there. An XGBoost
JSON does not carry them. Serving XGBoost without them would leave every
category unknown — the model would answer, confidently, having been told
nothing about which antibiotic was asked about.

They are therefore exported separately into `categories.json`, taken from the
prepared frame the notebook trained on. The export **checks them against the
served LightGBM model and refuses to write a bundle if any of the five lists
differ**; they are identical, which is the evidence that both models saw the
same cleaning run:

| column | levels |
|---|---|
| Antibiotic | 126 |
| drug_class | 23 |
| genus | 38 |
| species | 83 |
| mic_sign | 7 |

### 2. The category codes

LightGBM re-maps a pandas `category` column against the levels it trained on.
XGBoost takes the column's integer codes as given. `features_frame()` builds
each categorical column with `astype('category')`, whose levels are only the
values present in *that batch* — so for a one-row request, whatever antibiotic
was asked about is code 0.

`XGBForecaster.predict()` therefore re-imposes the training levels before
building the `DMatrix`. A value outside them becomes a missing category, which
is how LightGBM treats an unknown one too, so the evidence panel's "unknown
category" warnings keep meaning what they say.

The test for this is that a row scores identically alone and inside a batch
(`test_one_row_scores_the_same_alone_as_in_a_batch`).

### 3. The tree count — the bug that nearly shipped

The tuning run used early stopping and stopped at iteration 651. The saved file
holds **702** trees; the model that was measured is the first **652**.
`comparison.csv` records this in its own `size` column: "652 trees".

A plain `Booster.predict()` scores every tree in the file. Doing that disagreed
with notebook 08's saved test predictions on **217,859 of 1,569,432 rows
(13.9%)**, by up to **0.059** — easily enough to cross the 0.16 threshold and
flip a label. Nothing visible would have reported it. The page would have shown
a laboratory AUC of 0.9108 beside forecasts from a model that did not have it.

`XGBForecaster` reads `best_iteration` off the booster and scores
`iteration_range=(0, best_iteration + 1)`. With that, the served path
reproduces the notebook's saved predictions **exactly** — maximum difference
`0.000e+00` across all 1,569,432 test rows, calibrator included.

## The bundle

`scripts/export_xgb_forecaster.py` builds
`backend/trained_models/forecast_xgb/` from the notebook's artefacts, which
live under `experiments/results/` and are neither committed nor deployed:

| file | what it is |
|---|---|
| `model.json` | the booster, 28 MB, 702 trees of which 652 are scored |
| `calibration.json` | the isotonic calibrator and the threshold, 0.16 |
| `categories.json` | the five level lists, in feature order |
| `metrics.json` | the test numbers, in the `amr-model-metrics/1` schema |

The export is not a copy job. It refuses to write a bundle unless the category
levels match the served model, and it **recomputes six rates** — overall and
laboratory very major error, major error and accuracy — from the saved test
predictions at the serving threshold, and stops if any disagrees with
`comparison.csv` by more than 0.0005. Only the AUCs and their intervals are
taken from the CSV as given. The point is that the numbers on the page and the
model answering the request cannot drift apart silently.

Run it after any re-tune:

```bash
python scripts/export_xgb_forecaster.py
```

## Cost of serving it (if it were switched on)

Measured on the real application, Django and every model loaded, then a
forecast run:

| | resident memory |
|---|---|
| LightGBM | 186 MB |
| XGBoost | 220 MB |

**+35 MB**, which is 43% of Render's 512 MB free instance against 36%. The
`xgboost` wheel is another 56 MB on disk at build time. Note that LightGBM is
loaded either way — the k-mer, genome and timeline models all use it — so the
switch adds a library rather than replacing one.

(An earlier estimate of +163 MB was wrong: it measured `import xgboost` into a
bare interpreter, which counts the numpy and scipy that pandas, Django and
lightgbm have already loaded in the real process.)

## Falling back

`_open_forecaster()` falls back to LightGBM, with a message on stdout, rather
than failing, when `FORECAST_MODEL=xgboost` but:

- `forecast_xgb/model.json` is absent, or
- `xgboost` is not installed, or
- the bundle fails to load for any other reason.

An instance too small for XGBoost should still answer, with the model it does
have. To go back deliberately, remove the variable from the Render dashboard
and redeploy; nothing has to be uninstalled.

## The library can serve it too, from 0.4.0

`amrpredict` 0.4.0 bundles the same `forecast_xgb/` directory and reads the
same `FORECAST_MODEL` variable, so with the same setting the library and the
API give the same probability for the same isolate. With both unset — the
default — both answer with LightGBM:

```bash
pip install "amrpredict[xgboost]"
FORECAST_MODEL=xgboost python -c "import amrpredict; print(amrpredict.forecast('ciprofloxacin', taxon_id=562, mic_value=4)['model_used'])"
# XGBoost (trained)
```

`xgboost` is an **optional extra**, not a hard dependency: LightGBM answers by
default, so an install that does not need XGBoost does not pay for it. With
`FORECAST_MODEL=xgboost` set but the extra missing, the library logs

> No module named 'xgboost'. Install amrpredict[xgboost] to serve it. Using
> LightGBM instead.

and answers with LightGBM rather than failing — the same rule the backend
follows. Both behaviours were checked from a clean virtual environment against
the built wheel.

`backend/tests/test_library_parity.py` now **passes** under either setting
instead of skipping. It still skips, with a message naming the cause, if the
two ever hold different runs — an installed `amrpredict` older than 0.4.0, or a
backend promoted without `experiments/sync_library.py`.

`sync_library.py` copies the bundle, so it is part of the normal promotion
routine and cannot be forgotten silently.

## Tests

`backend/tests/test_xgb_forecaster.py`, 11 tests: the tree range, the exported
levels, the threshold and calibrator, the metrics schema, the algorithm the
predictor reports, the `calibrated` flag, the batch/single-row agreement, that
an unknown antibiotic is not scored as the first one, and that the committed
levels still match the served LightGBM. They skip when the bundle or the
package is missing.
