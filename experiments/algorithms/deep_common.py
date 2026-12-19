"""What the deep-learning algorithms share: seeding, threads, early stopping.

PyTorch is imported inside the functions, never at module level, so the rest
of the harness (and CI, which has no PyTorch) can import `algorithms` freely.
Install for these models only:

    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
"""
import copy
import os
import time

import numpy as np
from sklearn.metrics import roc_auc_score


def setup_torch(seed=42, threads=None):
    """Seed everything a run touches and use the physical cores only.

    Hyper-threads slow PyTorch's CPU kernels down, so the default is half the
    logical processors (4 on the project laptop's i5-10310U).
    """
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads or max(1, (os.cpu_count() or 2) // 2))
    return torch


def safe_auc(y, score):
    """ROC AUC, or NaN when only one class is present."""
    y = np.asarray(y)
    if y.min() == y.max():
        return float('nan')
    return float(roc_auc_score(y, score))


class EarlyStopping:
    """Keep the weights of the best validation epoch; stop after `patience` worse ones.

    The validation rows are the ones run.py already sets aside for LightGBM's
    early stopping, grouped by genome, so the deep models are stopped by the
    same rule on the same rows.
    """

    def __init__(self, patience=3):
        self.patience = patience
        self.best = -np.inf
        self.best_epoch = 0
        self.best_state = None
        self.bad = 0
        self.history = []

    def step(self, epoch, score, module):
        """Record one epoch; True means stop now."""
        self.history.append(round(float(score), 5))
        if score > self.best:
            self.best, self.best_epoch, self.bad = float(score), epoch, 0
            self.best_state = copy.deepcopy(module.state_dict())
        else:
            self.bad += 1
        return self.bad >= self.patience

    def restore(self, module):
        if self.best_state is not None:
            module.load_state_dict(self.best_state)


def log_epoch(tag, epoch, loss, val_auc, t0):
    print(f'[{tag}] epoch {epoch:2d}  loss {loss:.4f}  val AUC {val_auc:.4f}  '
          f'({time.time() - t0:.0f}s)', flush=True)


def n_parameters(module, trainable_only=False):
    return int(sum(p.numel() for p in module.parameters()
                   if p.requires_grad or not trainable_only))
