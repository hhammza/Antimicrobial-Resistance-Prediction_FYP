"""Serving XGBoost gives the probabilities notebook 08 measured.

    python -m unittest discover -s backend/tests

FORECAST_MODEL=xgboost swaps the booster behind /api/forecast/ for the tuned
XGBoost from notebooks/08_model_tuning.ipynb. Two things about that swap would
be wrong in a way no page could show, so they are pinned here.

The first is the category codes. LightGBM stores its pandas category levels in
the model file and re-maps a column against them; XGBoost takes the codes as
given, and features_frame() builds each categorical column with
astype('category'), whose levels are only the values in that one batch. Without
the re-mapping in xgb_forecaster.predict(), a one-row request would score
whatever antibiotic was asked about as category 0 - a confident answer about
the wrong drug. The test for it is that a row scores the same alone as it does
inside a batch.

The second is the tree count. The run stopped early at iteration 651, so the
file holds 702 trees and the measured model is the first 652 (comparison.csv
records "652 trees"). Scoring all 702 disagreed with the notebook's saved
predictions on 217,859 of 1,569,432 test rows, by up to 0.059 - enough to cross
the 0.16 threshold and flip the label. Nothing visible would have reported it:
the page would show the lab AUC of a model that was not answering.
"""
import json
import os
import sys
import unittest

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND)

BUNDLE = os.path.join(BACKEND, 'trained_models', 'forecast_xgb')

try:
    import xgboost  # noqa: F401
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


@unittest.skipUnless(os.path.exists(os.path.join(BUNDLE, 'model.json')),
                     'no XGBoost bundle (scripts/export_xgb_forecaster.py)')
@unittest.skipUnless(HAS_XGBOOST, 'xgboost is not installed')
class Bundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ml_models.xgb_forecaster import XGBForecaster
        cls.model = XGBForecaster(BUNDLE)

    def test_scores_the_early_stopping_tree_range(self):
        """Not every tree in the file: the first best_iteration + 1."""
        self.assertEqual(self.model.n_rounds, 652)
        self.assertEqual(self.model.booster.num_boosted_rounds(), 702)

    def test_carries_the_levels_an_xgboost_file_cannot(self):
        """pandas_categorical reads like a LightGBM booster's, in feature order."""
        from ml_models.xgb_forecaster import CAT_FEATURES
        self.assertEqual(len(self.model.pandas_categorical), len(CAT_FEATURES))
        self.assertEqual([len(v) for v in self.model.pandas_categorical],
                         [126, 23, 38, 83, 7])
        self.assertIn('ciprofloxacin', self.model.pandas_categorical[0])

    def test_threshold_and_calibrator_are_the_tuned_ones(self):
        self.assertEqual(self.model.threshold, 0.16)
        self.assertEqual(self.model.calibration['method'], 'isotonic')
        self.assertEqual(len(self.model.calibration['x']),
                         len(self.model.calibration['y']))

    def test_metrics_follow_the_project_schema(self):
        """The frontend reads these keys; a different shape shows 'not measured'."""
        m = self.model.metrics
        self.assertEqual(m['schema'], 'amr-model-metrics/1')
        self.assertEqual(m['run_id'], 'nb08_xgboost_tuned')
        for key in ('auc_roc', 'auc_roc_ci', 'recall', 'very_major_error',
                    'major_error', 'tp', 'fp', 'tn', 'fn'):
            self.assertIn(key, m['test'], key)
        self.assertAlmostEqual(m['test']['auc_roc_lab'], 0.9108, places=4)
        # The protocol caps very major error at 10%; this model sits just inside
        # it, which is the whole reason the number is asserted and not just read.
        self.assertLess(m['test']['very_major_error'], 0.10)


@unittest.skipUnless(os.path.exists(os.path.join(BUNDLE, 'model.json')),
                     'no XGBoost bundle (scripts/export_xgb_forecaster.py)')
@unittest.skipUnless(HAS_XGBOOST, 'xgboost is not installed')
class ServedThroughThePredictor(unittest.TestCase):
    """The predictor with FORECAST_MODEL=xgboost, built the way the app builds it."""

    @classmethod
    def setUpClass(cls):
        os.environ['FORECAST_MODEL'] = 'xgboost'
        for name in [m for m in list(sys.modules)
                     if m.endswith('lgbm_predictor') or m.endswith('xgb_forecaster')]:
            del sys.modules[name]
        from ml_models.lgbm_predictor import LGBMResistancePredictor
        cls.predictor = LGBMResistancePredictor(os.path.join(BACKEND, 'trained_models'))

    @classmethod
    def tearDownClass(cls):
        os.environ.pop('FORECAST_MODEL', None)
        for name in [m for m in list(sys.modules)
                     if m.endswith('lgbm_predictor') or m.endswith('xgb_forecaster')]:
            del sys.modules[name]

    def test_loads_xgboost_and_says_so(self):
        self.assertTrue(self.predictor.is_trained)
        self.assertEqual(self.predictor.algorithm, 'XGBoost')
        self.assertEqual(self.predictor.status['model_type'],
                         'XGBoost Gradient Boosting')

    def test_takes_the_bundles_threshold_not_the_lightgbm_runs(self):
        self.assertEqual(self.predictor.threshold, 0.16)
        self.assertEqual(self.predictor.run_id, 'nb08_xgboost_tuned')

    def test_reads_the_category_levels(self):
        """Without categories.json these sets are empty and every value is unknown."""
        self.assertIn('ciprofloxacin', self.predictor.known['Antibiotic'])
        self.assertIn('escherichia', self.predictor.known['genus'])
        self.assertEqual(len(self.predictor.known['mic_sign']), 7)

    def test_a_forecast_is_labelled_xgboost_and_calibrated(self):
        out = self.predictor.predict(antibiotic='ciprofloxacin', taxon_id=562,
                                     mic_value=4, mic_sign='>=',
                                     genus='Escherichia', species='coli')
        self.assertEqual(out['model_used'], 'XGBoost (trained)')
        self.assertEqual(out['model_run'], 'nb08_xgboost_tuned')
        self.assertEqual(out['threshold'], 0.16)
        # The flag compared model_used against a hard-coded 'LightGBM (trained)'
        # before the swap, so it read False for every XGBoost forecast.
        self.assertTrue(out['calibrated'])

    def test_one_row_scores_the_same_alone_as_in_a_batch(self):
        """The category-code trap: batch-local levels would make these differ."""
        import pandas as pd

        rows = pd.DataFrame([
            {'antibiotic': 'ciprofloxacin', 'taxon_id': 562, 'mic_value': 4,
             'mic_sign': '>=', 'genus': 'Escherichia', 'species': 'coli'},
            {'antibiotic': 'meropenem', 'taxon_id': 573, 'mic_value': 0.25,
             'mic_sign': '<=', 'genus': 'Klebsiella', 'species': 'pneumoniae'},
            {'antibiotic': 'vancomycin', 'taxon_id': 1280, 'mic_value': 1,
             'mic_sign': '=', 'genus': 'Staphylococcus', 'species': 'aureus'},
        ])
        together = self.predictor.predict_frame(rows)
        for i in range(len(rows)):
            alone = self.predictor.predict_frame(rows.iloc[[i]])
            self.assertAlmostEqual(float(alone[0]), float(together[i]), places=12,
                                   msg=f'row {i} scores differently on its own')

    def test_an_unknown_antibiotic_is_not_silently_scored_as_the_first_one(self):
        known = self.predictor.predict_frame(_frame('ciprofloxacin'))
        made_up = self.predictor.predict_frame(_frame('not-an-antibiotic'))
        self.assertNotAlmostEqual(float(known[0]), float(made_up[0]), places=6)


def _frame(antibiotic):
    import pandas as pd
    return pd.DataFrame([{'antibiotic': antibiotic, 'taxon_id': 562,
                          'mic_value': 4, 'mic_sign': '>=',
                          'genus': 'Escherichia', 'species': 'coli'}])


@unittest.skipUnless(os.path.exists(os.path.join(BUNDLE, 'model.json')),
                     'no XGBoost bundle (scripts/export_xgb_forecaster.py)')
class Fallback(unittest.TestCase):
    def test_category_levels_match_the_served_lightgbm(self):
        """Both were trained on the same prepared frame; the codes must agree.

        If they ever diverge the export script stops, but the committed bundle
        is what gets served, so the committed levels are what matters.
        """
        import lightgbm as lgb

        served = lgb.Booster(model_file=os.path.join(
            BACKEND, 'trained_models', 'amr_lgbm_final_model.txt'))
        with open(os.path.join(BUNDLE, 'categories.json'), encoding='utf-8') as fh:
            mine = json.load(fh)
        for name, levels in zip(mine['order'], served.pandas_categorical):
            self.assertEqual(mine['levels'][name], [str(v) for v in levels], name)


if __name__ == '__main__':
    unittest.main()
