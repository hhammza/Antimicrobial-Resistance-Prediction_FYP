"""Deep neural network (multilayer perceptron) on the same rows and columns.

The deep-learning counterpart of the boosting models. It receives exactly the
columns a config gives every other algorithm, so it is judged on the same
rows, split, validation slice, threshold rule and metrics as LightGBM.

  * categorical columns (Antibiotic, drug_class, genus, species, mic_sign):
    learned embeddings, one vector per level ("entity embeddings"); index 0
    is kept for a level that is missing or was not seen in training
  * numeric columns: a missing value becomes the training median plus a 0/1
    "was missing" column (a network cannot take NaN, unlike LightGBM); then
    every column is standardised with the training mean and SD
  * hidden layers: Linear -> batch norm -> ReLU -> dropout; one logit out
  * AdamW, binary cross-entropy weighted for class balance (like
    `is_unbalance` in LightGBM and `class_weight` in the scikit-learn models)
  * early stopping on validation AUC; the best epoch's weights are kept

Config:
    {"model": {"type": "mlp",
               "params": {"hidden": [256, 128], "dropout": 0.2, "lr": 0.001}}}
"""
import time

import numpy as np
import pandas as pd

from .deep_common import EarlyStopping, log_epoch, n_parameters, safe_auc, setup_torch


def _build_net(cardinalities, emb_dims, n_num, hidden, dropout):
    import torch
    from torch import nn

    class TabularMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.embs = nn.ModuleList([nn.Embedding(c + 1, d)
                                       for c, d in zip(cardinalities, emb_dims)])
            layers, width = [], sum(emb_dims) + n_num
            for h in hidden:
                layers += [nn.Linear(width, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
                width = h
            layers.append(nn.Linear(width, 1))
            self.body = nn.Sequential(*layers)

        def forward(self, cat, num):
            parts = [emb(cat[:, i]) for i, emb in enumerate(self.embs)]
            return self.body(torch.cat(parts + [num], dim=1)).squeeze(1)

    return TabularMLP()


class MLPModel:
    name = 'mlp'

    DEFAULTS = {
        'hidden': [256, 128],
        'dropout': 0.2,
        'lr': 1e-3,
        'weight_decay': 1e-5,
        'batch_size': 1024,
        'max_epochs': 30,
        'patience': 3,              # epochs without a better validation AUC
        'balanced': True,           # pos_weight = negatives / positives
        'max_embedding_dim': 32,
        'seed': 42,
    }

    def __init__(self, params=None):
        self.params = {**self.DEFAULTS, **(params or {})}
        self.net = None
        self.stopper = None
        self.fit_info = {}

    # ── preprocessing (all statistics from the training rows) ────────────
    def _fit_preprocessing(self, X, cat_features):
        self.cat_cols = [c for c in cat_features if c in X.columns]
        self.num_cols = [c for c in X.columns if c not in self.cat_cols]
        self.levels = {}
        for c in self.cat_cols:
            col = X[c]
            cats = col.cat.categories if isinstance(col.dtype, pd.CategoricalDtype) \
                else pd.Index(sorted(col.dropna().astype(str).unique()))
            self.levels[c] = [str(v) for v in cats]
        num = X[self.num_cols].to_numpy(dtype=np.float32)
        nan_any = np.isnan(num).any(axis=0)
        self.nan_cols = [c for c, f in zip(self.num_cols, nan_any) if f]
        self.medians = np.nan_to_num(np.nanmedian(num, axis=0)).astype(np.float32) \
            if len(self.num_cols) else np.zeros(0, np.float32)
        full = self._numeric(X, standardise=False)
        self.means = full.mean(axis=0).astype(np.float32)
        sd = full.std(axis=0).astype(np.float32)
        self.sds = np.where(sd > 0, sd, 1.0).astype(np.float32)

    def _numeric(self, X, standardise=True):
        num = X[self.num_cols].to_numpy(dtype=np.float32)
        miss = np.isnan(num)
        flags = np.stack([miss[:, self.num_cols.index(c)] for c in self.nan_cols], axis=1) \
            .astype(np.float32) if self.nan_cols else np.zeros((len(X), 0), np.float32)
        num = np.where(miss, self.medians, num)
        out = np.concatenate([num, flags], axis=1).astype(np.float32)
        if standardise:
            out = (out - self.means) / self.sds
        return out

    def _categorical(self, X):
        codes = []
        for c in self.cat_cols:
            col = X[c]
            same = (isinstance(col.dtype, pd.CategoricalDtype)
                    and [str(v) for v in col.cat.categories] == self.levels[c])
            cat = col.cat if same else pd.Categorical(col.astype(str), categories=self.levels[c])
            codes.append(np.asarray(cat.codes, dtype=np.int64) + 1)   # -1 (unseen) -> 0
        return np.stack(codes, axis=1) if codes else np.zeros((len(X), 0), np.int64)

    # ── training ─────────────────────────────────────────────────────────
    def fit(self, X_tr, y_tr, X_val, y_val, cat_features):
        p = self.params
        torch = setup_torch(p['seed'])
        from torch import nn

        self.features = list(X_tr.columns)
        self._fit_preprocessing(X_tr, cat_features)
        cat_tr, num_tr = self._categorical(X_tr), self._numeric(X_tr)
        cat_va, num_va = self._categorical(X_val), self._numeric(X_val)
        y_tr = np.asarray(y_tr, dtype=np.float32)

        cards = [len(self.levels[c]) for c in self.cat_cols]
        emb_dims = [int(min(p['max_embedding_dim'], round(1.6 * (c + 1) ** 0.56))) for c in cards]
        self.arch = {'cardinalities': cards, 'emb_dims': emb_dims, 'n_num': num_tr.shape[1],
                     'hidden': list(p['hidden']), 'dropout': p['dropout']}
        self.net = _build_net(cards, emb_dims, num_tr.shape[1], p['hidden'], p['dropout'])

        pos = float(y_tr.sum())
        pos_weight = torch.tensor((len(y_tr) - pos) / max(pos, 1.0)) if p['balanced'] else None
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.AdamW(self.net.parameters(), lr=p['lr'], weight_decay=p['weight_decay'])

        t_cat, t_num, t_y = (torch.from_numpy(cat_tr), torch.from_numpy(num_tr), torch.from_numpy(y_tr))
        rng = np.random.default_rng(p['seed'])
        self.stopper = EarlyStopping(p['patience'])
        print(f'[mlp] {len(y_tr):,} rows, {len(self.cat_cols)} embedded + {num_tr.shape[1]} numeric '
              f'inputs, {n_parameters(self.net):,} parameters', flush=True)
        t0 = time.time()
        for epoch in range(1, p['max_epochs'] + 1):
            self.net.train()
            order = torch.from_numpy(rng.permutation(len(y_tr)))
            total, seen = 0.0, 0
            for start in range(0, len(order), p['batch_size']):
                idx = order[start:start + p['batch_size']]
                if len(idx) < 2:          # batch norm needs two rows
                    continue
                opt.zero_grad()
                loss = loss_fn(self.net(t_cat[idx], t_num[idx]), t_y[idx])
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
                seen += len(idx)
            val_auc = safe_auc(y_val, self._predict_arrays(cat_va, num_va))
            log_epoch('mlp', epoch, total / max(seen, 1), val_auc, t0)
            if self.stopper.step(epoch, val_auc, self.net):
                break
        self.stopper.restore(self.net)
        self.fit_info = {'epochs_run': epoch, 'seconds': round(time.time() - t0, 1)}
        return self

    def _predict_arrays(self, cat, num, batch=65536):
        import torch
        self.net.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(cat), batch):
                logit = self.net(torch.from_numpy(cat[s:s + batch]), torch.from_numpy(num[s:s + batch]))
                out.append(torch.sigmoid(logit).numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def predict_proba(self, X):
        X = X[self.features]
        return self._predict_arrays(self._categorical(X), self._numeric(X))

    def save(self, path):
        import torch
        torch.save({'state_dict': self.net.state_dict(), 'arch': self.arch, 'params': self.params,
                    'features': self.features, 'cat_cols': self.cat_cols, 'num_cols': self.num_cols,
                    'levels': self.levels, 'nan_cols': self.nan_cols, 'medians': self.medians,
                    'means': self.means, 'sds': self.sds}, path + '.pt')

    @property
    def info(self):
        s = self.stopper
        return {'kind': self.name, 'params': self.params, 'architecture': self.arch,
                'n_parameters': n_parameters(self.net) if self.net is not None else None,
                'best_epoch': s.best_epoch if s else None,
                'best_val_auc': round(s.best, 5) if s else None,
                'val_auc_by_epoch': s.history if s else None, **self.fit_info}
