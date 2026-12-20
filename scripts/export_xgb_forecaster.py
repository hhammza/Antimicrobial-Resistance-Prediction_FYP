"""Package notebook 08's XGBoost forecaster for the backend to serve.

    python scripts/export_xgb_forecaster.py

Notebook 08 compared nine models on the complete data and XGBoost came top on
laboratory-measured test rows (lab AUC 0.9108 against the served LightGBM's
0.9081). Its artefacts live under experiments/results/, which is gitignored and
never deployed, so this script copies what the backend needs into
backend/trained_models/forecast_xgb/:

    model.json        the booster, 702 trees of which the first 652 are scored
    calibration.json  the isotonic calibrator and the threshold, 0.16
    categories.json   the pandas category levels, in FINAL_FEATURES order
    metrics.json      the test numbers, in the amr-model-metrics/1 schema the
                      rest of the project reads (progress/formats/README.md)

categories.json exists because of a real difference between the two libraries:
a LightGBM booster carries its pandas category levels inside the model file
(`Booster.pandas_categorical`, which lgbm_predictor.py reads), and an XGBoost
JSON does not. Serving XGBoost without them would encode 'ciprofloxacin' as a
different integer than training did, and every prediction would be quietly
wrong rather than failing.

The levels are taken from the prepared frame the notebook trained on and are
checked here against the served LightGBM model, which must agree: the two were
trained on the same cleaning run, and if they ever disagree the export stops
rather than ship a mismatch.
"""
import io
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'experiments', 'results', 'forecast_comparison',
                   'complete_tuned')
PREPARED = os.path.join(ROOT, 'experiments', 'cache', 'nb07_prepared_v7_seed42.pkl')
OUT = os.path.join(ROOT, 'backend', 'trained_models', 'forecast_xgb')
SERVED_LGBM = os.path.join(ROOT, 'backend', 'trained_models', 'amr_lgbm_final_model.txt')

# The order lgbm_predictor.py builds its frame in. categories.json is written
# in this order so the two cannot drift apart.
CAT_FEATURES = ['Antibiotic', 'drug_class', 'genus', 'species', 'mic_sign']


def die(message):
    print(f'STOPPED: {message}')
    sys.exit(1)


def main():
    import pandas as pd

    for path in (os.path.join(SRC, 'models', 'xgboost.json'),
                 os.path.join(SRC, 'models', 'calibration.json'),
                 os.path.join(SRC, 'comparison.csv'), PREPARED):
        if not os.path.exists(path):
            die(f'{os.path.relpath(path, ROOT)} is missing. Run notebook 08 first.')

    print('Reading the levels the notebook trained on...')
    prepared = pd.read_pickle(PREPARED)
    levels = {c: [str(v) for v in prepared['X_test'][c].cat.categories]
              for c in CAT_FEATURES}
    for name, values in levels.items():
        print(f'  {name:12} {len(values):4} levels')

    print('Checking them against the served LightGBM...')
    try:
        import lightgbm as lgb
        served = lgb.Booster(model_file=SERVED_LGBM).pandas_categorical or []
    except Exception as exc:                       # noqa: BLE001 - reported, not raised
        die(f'could not read the served model to compare levels: {exc}')
    if len(served) != len(CAT_FEATURES):
        die(f'the served model has {len(served)} categorical columns, expected '
            f'{len(CAT_FEATURES)}')
    for name, mine in zip(CAT_FEATURES, served):
        if [str(v) for v in mine] != levels[name]:
            die(f'the {name} levels differ between the served model and the '
                'notebook. The two were trained on different cleaning runs, so '
                'serving this model would encode categories wrongly.')
    print('  identical on all five columns')

    calibration = json.load(io.open(os.path.join(SRC, 'models', 'calibration.json'),
                                    encoding='utf-8'))['XGBoost']
    row = pd.read_csv(os.path.join(SRC, 'comparison.csv'), index_col=0).loc['XGBoost']

    os.makedirs(OUT, exist_ok=True)
    shutil.copyfile(os.path.join(SRC, 'models', 'xgboost.json'),
                    os.path.join(OUT, 'model.json'))

    write(os.path.join(OUT, 'categories.json'),
          {'order': CAT_FEATURES, 'levels': levels})
    # Rounded: the notebook swept the threshold on a 0.01 grid and 0.16 came
    # back as 0.16000000000000003, which would be shown to a reader as-is.
    threshold = round(float(calibration['threshold']), 4)
    write(os.path.join(OUT, 'calibration.json'),
          {'calibration': calibration['calibrator'], 'threshold': threshold})
    scored, total = read_best_iteration(os.path.join(OUT, 'model.json'))
    print(f'Scoring the first {scored} of {total} trees (early stopping).')
    write(os.path.join(OUT, 'metrics.json'),
          build_metrics(calibration, threshold, row, scored, total))

    size = os.path.getsize(os.path.join(OUT, 'model.json')) / 1e6
    print(f'\nWrote {os.path.relpath(OUT, ROOT)}  (model.json {size:.1f} MB, '
          f'threshold {threshold}, lab AUC {row["lab AUC"]:.4f})')
    print('Set FORECAST_MODEL=xgboost to serve it; unset to go back to LightGBM.')


def build_metrics(calibration, threshold, row, scored, total):
    """The amr-model-metrics/1 block /api/health/ and the model report read.

    The confusion counts are recomputed here from notebook 08's saved test
    predictions at the serving threshold, rather than copied from
    comparison.csv, which reports rates and not counts. Every rate recomputed
    here is then checked against the CSV's own, on all rows and on the
    laboratory-measured subset, and a disagreement stops the export: the two
    files must describe the same run or the numbers on the page are fiction.
    Only the AUCs and their intervals are taken from the CSV as given.

    The data block is carried over from the LightGBM run's metrics because both
    models were trained on the same prepared frame - the same cleaning, the
    same genome-grouped split, the same seed. The category check above is what
    makes that safe to assert.
    """
    import numpy as np
    import pandas as pd

    preds = os.path.join(SRC, 'test_predictions.parquet')
    if not os.path.exists(preds):
        die('test_predictions.parquet is missing; re-run notebook 08 to get the '
            'saved test predictions the metrics are computed from.')
    saved = pd.read_parquet(preds, columns=['XGBoost', 'y_true', 'lab'])
    prob = saved['XGBoost'].to_numpy()
    y = saved['y_true'].to_numpy().astype(int)
    lab = saved['lab'].to_numpy().astype(bool)

    def counts(mask):
        hit = prob[mask] >= threshold
        truth = y[mask]
        tp = int(((truth == 1) & hit).sum())
        fn = int(((truth == 1) & ~hit).sum())
        fp = int(((truth == 0) & hit).sum())
        tn = int(((truth == 0) & ~hit).sum())
        return tp, fp, tn, fn

    everywhere = np.ones(len(y), dtype=bool)
    tp, fp, tn, fn = counts(everywhere)
    recall = tp / (tp + fn)
    vme = fn / (tp + fn)              # a resistant isolate called susceptible
    me = fp / (fp + tn)               # a susceptible isolate called resistant
    precision = tp / (tp + fp) if tp + fp else 0.0
    ltp, lfp, ltn, lfn = counts(lab)

    checks = (
        ('VME', vme, 'missed resistant (VME)'),
        ('ME', me, 'false resistant (ME)'),
        ('accuracy', (tp + tn) / len(y), 'accuracy'),
        ('lab VME', lfn / (ltp + lfn), 'lab VME'),
        ('lab ME', lfp / (lfp + ltn), 'lab ME'),
        ('lab accuracy', (ltp + ltn) / int(lab.sum()), 'lab accuracy'),
    )
    for name, mine, column in checks:
        theirs = float(row[column])
        if abs(mine - theirs) > 5e-4:
            die(f'{name} recomputed here is {mine:.4f} but comparison.csv says '
                f'{theirs:.4f}. The saved predictions and the CSV describe '
                'different runs; re-run notebook 08.')
    print(f'  {len(checks)} rates recomputed from the saved predictions all '
          'agree with comparison.csv')
    print(f'  VME {vme:.4f}, ME {me:.4f}, lab VME {lfn / (ltp + lfn):.4f} '
          f'on {int(lab.sum()):,} laboratory rows')

    lgbm_metrics = {}
    lgbm_path = os.path.join(ROOT, 'backend', 'trained_models', 'lgbm_metrics.json')
    if os.path.exists(lgbm_path):
        lgbm_metrics = json.load(io.open(lgbm_path, encoding='utf-8'))

    return {
        'schema': 'amr-model-metrics/1',
        'model': 'xgboost_forecaster',
        'page': '/forecast',
        'run_id': 'nb08_xgboost_tuned',
        'description': (
            'Tuned XGBoost from notebooks/08_model_tuning.ipynb, the best of the '
            'nine models compared on laboratory-measured test rows. Same prepared '
            'data, split and seed as the LightGBM run D3_forecaster_deploy_v7.'),
        'algorithm': f'XGBoost, {scored} of {total} trees (early stopping)',
        'trees_scored': scored,
        'trees_total': total,
        'trained_at': file_time(os.path.join(SRC, 'models', 'xgboost.json')),
        'promoted_at': None,
        'evaluation': dict(lgbm_metrics.get('evaluation') or {},
                           comparison='experiments/results/forecast_comparison/'
                                      'complete_tuned/comparison.csv'),
        'threshold': threshold,
        'threshold_rule': lgbm_metrics.get('threshold_rule', ''),
        'calibration': {'method': calibration['calibrator']['method']},
        'test': {
            'n': len(y),
            'prevalence': round(float(y.mean()), 4),
            'auc_roc': float(row['AUC']),
            'auc_roc_ci': [float(row['AUC low']), float(row['AUC high'])],
            'f1': round(2 * precision * recall / (precision + recall), 4) if precision else 0.0,
            'accuracy': round((tp + tn) / len(y), 4),
            'recall': round(recall, 4),
            'specificity': round(tn / (tn + fp), 4),
            'very_major_error': round(vme, 4),
            'major_error': round(me, 4),
            'brier': float(row['Brier']),
            'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            # The laboratory-measured subset, the figure the model was chosen on
            'auc_roc_lab': float(row['lab AUC']),
            'auc_roc_lab_ci': [float(row['lab AUC low']), float(row['lab AUC high'])],
            'n_lab': int(lab.sum()),
            'lab_accuracy': round((ltp + ltn) / int(lab.sum()), 4),
            'recall_lab': round(ltp / (ltp + lfn), 4),
            'very_major_error_lab': round(lfn / (ltp + lfn), 4),
            'major_error_lab': round(lfp / (lfp + ltn), 4),
        },
        'data': lgbm_metrics.get('data'),
    }


def file_time(path):
    import datetime
    stamp = datetime.datetime.fromtimestamp(os.path.getmtime(path),
                                            tz=datetime.timezone.utc)
    return stamp.replace(microsecond=0).isoformat()


def read_best_iteration(model_path):
    """(trees scored, trees in the file) for the exported booster."""
    import xgboost as xgb
    booster = xgb.Booster()
    booster.load_model(model_path)
    total = booster.num_boosted_rounds()
    best = booster.attr('best_iteration')
    return ((int(best) + 1) if best else total), total


def write(path, payload):
    with io.open(path, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh)


if __name__ == '__main__':
    main()
