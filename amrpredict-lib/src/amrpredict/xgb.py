"""The XGBoost forecaster, as a drop-in for the LightGBM booster.

LGBMResistancePredictor (lgbm.py) builds the feature frame, looks up the resistance
rates, maps unknown categories and assembles the evidence panel; the only thing
it asks of the model object is `.predict(X)` on that frame and the category
levels it was trained on. XGBForecaster provides both, so setting
FORECAST_MODEL=xgboost changes which booster scores the frame and nothing
else. The deployed API reads the same variable, so the library and the API
agree whenever they are given the same setting.

Two differences between the libraries are handled here, and they are the whole
reason this file exists:

1. A LightGBM model file carries its pandas category levels inside it
   (`Booster.pandas_categorical`); an XGBoost JSON does not. The levels are
   loaded from categories.json, written by the project's scripts/export_xgb_forecaster.py and copied in by
   experiments/sync_library.py,
   and exposed under the same attribute name.

2. LightGBM re-maps a pandas `category` column against the levels it trained
   on. XGBoost takes the column's codes as given, and features_frame() builds
   each column with `astype('category')`, whose levels are only the values in
   that batch - so a single-row request would hand XGBoost the code 0 for
   whatever antibiotic was asked about. predict() therefore re-imposes the
   training levels before scoring. A value outside them becomes a missing
   category, which is how LightGBM treats an unknown one too.

And one thing that is not a difference between libraries but a trap all the
same: the run stopped early at iteration 651, so the file holds 702 trees but
the model that was scored uses the first 652. A plain Booster.predict() uses
every tree, which disagreed with notebook 08's saved predictions on 217,859 of
1,569,432 test rows, by up to 0.059 - enough to cross the 0.16 threshold. The
forecast is served through the same tree range the notebook measured, so the
lab AUC on the page is the lab AUC of the model answering the request.
"""
import io
import json
import os

import pandas as pd

# The categorical columns, in the order the model's feature list has them.
# categories.json records its own order and is checked against this on load.
CAT_FEATURES = ['Antibiotic', 'drug_class', 'genus', 'species', 'mic_sign']


class XGBForecaster:
    """Loads backend/trained_models/forecast_xgb/ and scores feature frames."""

    def __init__(self, bundle_dir):
        import xgboost as xgb

        self.bundle_dir = bundle_dir
        self.booster = xgb.Booster()
        self.booster.load_model(os.path.join(bundle_dir, 'model.json'))
        # Trees to score with: the early-stopping point, as the sklearn wrapper
        # that trained and evaluated it used (best_iteration + 1), falling back
        # to every tree if the run did not stop early.
        best = self.booster.attr('best_iteration')
        self.n_rounds = (int(best) + 1) if best else self.booster.num_boosted_rounds()

        cats = self._read('categories.json')
        order = cats.get('order') or CAT_FEATURES
        if list(order) != CAT_FEATURES:
            raise ValueError(
                f'categories.json lists {list(order)}, but the feature frame is '
                f'built as {CAT_FEATURES}. Re-run scripts/export_xgb_forecaster.py.')
        # Kept in feature order, so `pandas_categorical` reads exactly like a
        # LightGBM booster's and lgbm_predictor can zip it against CAT_FEATURES.
        self.pandas_categorical = [list(cats['levels'][c]) for c in CAT_FEATURES]
        self._levels = {c: list(cats['levels'][c]) for c in CAT_FEATURES}

        calibration = self._read('calibration.json')
        self.calibration = calibration['calibration']
        self.threshold = float(calibration['threshold'])
        self.metrics = self._read('metrics.json')

    def _read(self, name):
        with io.open(os.path.join(self.bundle_dir, name), encoding='utf-8') as fh:
            return json.load(fh)

    def predict(self, X):
        """Raw P(resistant) per row, uncalibrated - the caller calibrates.

        Same signature and return shape as lightgbm.Booster.predict, so
        predict_frame() and predict() in lgbm_predictor need no special case.
        """
        import xgboost as xgb

        frame = X.copy()
        for col in CAT_FEATURES:
            if col in frame:
                frame[col] = pd.Categorical(frame[col].astype(str),
                                            categories=self._levels[col])
        return self.booster.predict(xgb.DMatrix(frame, enable_categorical=True),
                                    iteration_range=(0, self.n_rounds))
