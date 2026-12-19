"""Deep genome models: a CNN on each genome's k-mer image, and transfer learning.

Input: the genome as an image. The 4,096 6-mer frequencies of a genome are
laid out as a 64 x 64 picture, the frequency chaos game representation
(FCGR): each base picks a quadrant (A bottom-left, C top-left, G top-right,
T bottom-right), the last base of a 6-mer the largest quadrant, so 6-mers
that end alike sit next to each other and a 3 x 3 convolution sees related
6-mers together. Pixel value: log2 of the 6-mer's frequency against a genome
where every 6-mer is equally common (0 = as expected), then standardised with
the training genomes' mean and SD. Genome GC content and log length go in
beside the image, as they do for the k-mer LightGBM model.

Output: one logit per antibiotic (multi-task). The network reads a genome
once and scores every drug; a row (genome, antibiotic) takes its drug's
logit. The loss is the binary cross-entropy over the rows of the genomes in a
batch, so a genome tested against 20 drugs is one image and 20 labels: about
18 times less work than one forward pass per row, which is what makes this
trainable on a laptop CPU.

arch "cnn": a small CNN trained from scratch (5 conv layers, batch norm,
max pooling, global average pooling, ~0.2 M parameters).

arch "resnet18": transfer learning. torchvision's ResNet18 with ImageNet
weights; the image is enlarged to 128 x 128 (each 6-mer a 2 x 2 block) and
copied to the 3 colour channels. Stage 1, feature extraction: every
pretrained layer frozen, only a new head trained. Stage 2, fine-tuning: the
last residual block (layer4) unfrozen at a 10x lower learning rate. The
frozen layers' output is computed once per genome and cached, so fine-tuning
costs only layer4 and the head.

Rows are passed in with their Genome ID (needs_genome_id below; run.py adds
the column) and the image is read from experiments/cache/kmer6_counts.npz.
The ID is a lookup key, never a learned input.

Config:
    {"data": {"genomes": "genomes_full", "min_genome_bp": 500000},
     "features": {"target_encoding": "none", "base": ["Antibiotic"]},
     "model": {"type": "genome_cnn", "params": {"arch": "cnn"}}}
"""
import os
import sys
import time

import numpy as np
import pandas as pd

from .deep_common import EarlyStopping, log_epoch, n_parameters, safe_auc, setup_torch

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS = os.path.dirname(HERE)

# FCGR corners, indexed by base code A C G T (the k-mer cache's order)
_X_BIT = np.array([0, 0, 1, 1])
_Y_BIT = np.array([0, 1, 1, 0])


def fcgr_pixel_index(k=6):
    """Flat pixel (row * 2**k + col) of every k-mer, k-mers in kmers.kmer_names order."""
    n = np.arange(4 ** k)
    x = np.zeros_like(n)
    y = np.zeros_like(n)
    for j in range(k):                       # j = 0 is the first base
        digit = (n // 4 ** (k - 1 - j)) % 4
        x |= _X_BIT[digit] << j              # the last base sets the top bit: its quadrant
        y |= _Y_BIT[digit] << j
    side = 2 ** k
    return (side - 1 - y) * side + x         # row 0 at the top: C and G are the top corners


def fcgr_images(counts6):
    """(n, 64, 64) float32: log2 of each 6-mer's frequency against a uniform genome."""
    counts = np.asarray(counts6, dtype=np.float32)
    n_kmers = counts.shape[1]
    total = counts.sum(axis=1, keepdims=True)
    rel = (counts + 0.5) / (total + 0.5 * n_kmers) * n_kmers
    img = np.empty_like(rel)
    img[:, fcgr_pixel_index(6)] = np.log2(rel)
    return img.reshape(-1, 64, 64)


def _build_cnn(n_drugs, n_extra, dropout):
    import torch
    from torch import nn

    def block(c_in, c_out):
        return [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()]

    class KmerImageCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                *block(1, 16), nn.MaxPool2d(2),                      # 64 -> 32
                *block(16, 32), nn.MaxPool2d(2),                     # 32 -> 16
                *block(32, 64), *block(64, 64), nn.MaxPool2d(2),     # 16 -> 8
                *block(64, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(128 + n_extra, 128), nn.ReLU(),
                                      nn.Dropout(dropout), nn.Linear(128, n_drugs))

        def forward(self, img, extra):
            return self.head(torch.cat([self.features(img), extra], dim=1))

    return KmerImageCNN()


def _build_resnet18(n_drugs, n_extra, dropout, pretrained=True):
    import torch
    from torch import nn
    from torchvision.models import ResNet18_Weights, resnet18

    base = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)

    class ResNet18Transfer(nn.Module):
        def __init__(self):
            super().__init__()
            # everything up to layer3 stays frozen in both stages
            self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool,
                                      base.layer1, base.layer2, base.layer3)
            self.layer4 = base.layer4
            self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(512 + n_extra, 256), nn.ReLU(),
                                      nn.Dropout(dropout), nn.Linear(256, n_drugs))

        @staticmethod
        def to_rgb(img):                      # (n, 1, 64, 64) -> (n, 3, 128, 128)
            return nn.functional.interpolate(img, scale_factor=2, mode='nearest').repeat(1, 3, 1, 1)

        def from_stem(self, h, extra):
            return self.head(torch.cat([self.pool(self.layer4(h)), extra], dim=1))

        def forward(self, img, extra):
            return self.from_stem(self.stem(self.to_rgb(img)), extra)

    return ResNet18Transfer()


class GenomeCNNModel:
    name = 'genome_cnn'
    #: run.py passes the Genome ID column to this model (a lookup key only)
    needs_genome_id = True

    DEFAULTS = {
        'arch': 'cnn',              # "cnn" (from scratch) or "resnet18" (transfer learning)
        'dropout': 0.3,
        'lr': 1e-3,
        'weight_decay': 1e-4,
        'batch_genomes': 64,        # genomes per step (each with all its drug rows)
        'max_epochs': 40,
        'patience': 5,
        'balanced': True,           # pos_weight = negatives / positives
        'seed': 42,
        # resnet18 only
        'pretrained': True,
        'head_epochs': 20,          # stage 1: frozen backbone, new head
        'head_patience': 4,
        'finetune': True,           # stage 2: unfreeze layer4
        'finetune_lr': 1e-4,
        'finetune_epochs': 8,
        'finetune_patience': 3,
    }

    def __init__(self, params=None):
        self.params = {**self.DEFAULTS, **(params or {})}
        self.net = None
        self.phases = {}

    # ── inputs ───────────────────────────────────────────────────────────
    def _load_cache(self):
        sys.path.insert(0, os.path.join(EXPERIMENTS, 'genome'))
        import kmers
        ids, counts, length, gc = kmers.load_counts()
        self._index = pd.Index(ids)
        self._counts, self._length, self._gc = counts, length, gc

    def _genome_pos(self, X):
        return self._index.get_indexer(X['Genome ID'].astype(str))

    def _drug_codes(self, X):
        return np.asarray(pd.Categorical(X['Antibiotic'].astype(str), categories=self.drugs).codes,
                          dtype=np.int64)

    def _inputs(self, pos):
        """Standardised image and extras tensors for cache positions `pos`."""
        import torch
        img = (fcgr_images(self._counts[pos]) - self.img_mean) / self.img_sd
        extra = np.stack([self._gc[pos].astype(np.float32),
                          np.log10(np.maximum(self._length[pos], 1)).astype(np.float32)], axis=1)
        extra = (extra - self.extra_mean) / self.extra_sd
        return (torch.from_numpy(np.ascontiguousarray(img[:, None], dtype=np.float32)),
                torch.from_numpy(extra.astype(np.float32)))

    # ── training ─────────────────────────────────────────────────────────
    def fit(self, X_tr, y_tr, X_val, y_val, cat_features):
        p = self.params
        torch = setup_torch(p['seed'])
        from torch import nn
        t0 = time.time()

        self._load_cache()
        col = X_tr['Antibiotic']
        self.drugs = [str(v) for v in (col.cat.categories if isinstance(col.dtype, pd.CategoricalDtype)
                                       else sorted(col.astype(str).unique()))]
        g_tr, g_va = self._genome_pos(X_tr), self._genome_pos(X_val)
        if (g_tr < 0).any() or (g_va < 0).any():
            raise ValueError('rows whose genome is not in the k-mer cache: use data.genomes = "genomes_full"')
        y_tr = np.asarray(y_tr, dtype=np.float32)
        self.y_va = np.asarray(y_val)
        self.prior_logit = float(np.log(y_tr.mean() / (1 - y_tr.mean())))

        # every genome this fit touches, numbered locally 0..n-1
        local = np.unique(np.concatenate([g_tr, g_va]))
        to_local = pd.Index(local)
        self.g_tr, self.g_va = to_local.get_indexer(g_tr), to_local.get_indexer(g_va)
        self.d_tr, self.d_va = self._drug_codes(X_tr), self._drug_codes(X_val)
        self.y_tr_t = torch.from_numpy(y_tr)
        self.fit_genomes = np.unique(self.g_tr)

        # standardisation from the fit genomes only
        fit_pos = local[self.fit_genomes]
        sample = fcgr_images(self._counts[fit_pos])
        self.img_mean, self.img_sd = float(sample.mean()), float(sample.std())
        del sample
        ex = np.stack([self._gc[fit_pos], np.log10(np.maximum(self._length[fit_pos], 1))], axis=1)
        self.extra_mean = ex.mean(axis=0).astype(np.float32)
        self.extra_sd = np.where(ex.std(axis=0) > 0, ex.std(axis=0), 1).astype(np.float32)
        self.img, self.extra = self._inputs(local)

        pos = float(y_tr.sum())
        pw = torch.tensor((len(y_tr) - pos) / max(pos, 1.0)) if p['balanced'] else None
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
        self.rng = np.random.default_rng(p['seed'])
        n_drugs = len(self.drugs)
        print(f'[{p["arch"]}] {len(y_tr):,} rows on {len(self.fit_genomes):,} genomes, '
              f'{n_drugs} antibiotics (one output each), validation {len(self.y_va):,} rows', flush=True)

        if p['arch'] == 'cnn':
            self.net = _build_cnn(n_drugs, 2, p['dropout'])
            print(f'[cnn] {n_parameters(self.net):,} parameters', flush=True)
            fwd = lambda gb: self.net(self.img[gb], self.extra[gb])      # noqa: E731
            stopper = self._train(fwd, [{'params': self.net.parameters(), 'lr': p['lr']}],
                                  p['max_epochs'], p['patience'], 'cnn', modules=[self.net])
            self.phases = {'cnn': {'best_epoch': stopper.best_epoch, 'best_val_auc': round(stopper.best, 5),
                                   'val_auc_by_epoch': list(stopper.history)}}
        elif p['arch'] == 'resnet18':
            self._fit_resnet(n_drugs)
        else:
            raise ValueError(f'unknown arch {p["arch"]!r}: "cnn" or "resnet18"')

        self.phases['seconds'] = round(time.time() - t0, 1)
        del self.img, self.extra, self.y_tr_t          # free the training tensors
        self.__dict__.pop('stem_out', None)
        self.__dict__.pop('feat', None)
        return self

    def _fit_resnet(self, n_drugs):
        import torch
        p = self.params
        self.net = _build_resnet18(n_drugs, 2, p['dropout'], p['pretrained'])
        net = self.net
        for prm in net.stem.parameters():
            prm.requires_grad = False
        net.stem.eval()
        print(f'[resnet18] {n_parameters(net):,} parameters, ImageNet weights: {p["pretrained"]}', flush=True)

        # frozen layers run once per genome
        t0 = time.time()
        outs = []
        with torch.no_grad():
            for s in range(0, len(self.img), 128):
                outs.append(net.stem(net.to_rgb(self.img[s:s + 128])))
        self.stem_out = torch.cat(outs)
        print(f'[resnet18] frozen layers cached: {tuple(self.stem_out.shape)} ({time.time() - t0:.0f}s)',
              flush=True)

        # stage 1: feature extraction, layer4 frozen too, new head only
        for prm in net.layer4.parameters():
            prm.requires_grad = False
        net.layer4.eval()
        with torch.no_grad():
            self.feat = torch.cat([net.pool(net.layer4(self.stem_out[s:s + 256]))
                                   for s in range(0, len(self.stem_out), 256)])
        fwd1 = lambda gb: net.head(torch.cat([self.feat[gb], self.extra[gb]], dim=1))   # noqa: E731
        stopper = self._train(fwd1, [{'params': net.head.parameters(), 'lr': p['lr']}],
                              p['head_epochs'], p['head_patience'], 'resnet18 frozen', modules=[net.head])
        self.phases = {'feature_extraction': {'best_epoch': stopper.best_epoch,
                                              'best_val_auc': round(stopper.best, 5),
                                              'val_auc_by_epoch': list(stopper.history)}}
        if not p['finetune']:
            return

        # stage 2: fine-tune layer4 (and the head) at a lower learning rate
        for prm in net.layer4.parameters():
            prm.requires_grad = True
        fwd2 = lambda gb: net.from_stem(self.stem_out[gb], self.extra[gb])   # noqa: E731
        groups = [{'params': net.layer4.parameters(), 'lr': p['finetune_lr']},
                  {'params': net.head.parameters(), 'lr': p['finetune_lr'] * 3}]
        before = stopper.best
        stopper = self._train(fwd2, groups, p['finetune_epochs'], p['finetune_patience'],
                              'resnet18 fine-tune', modules=[net.layer4, net.head], stopper=stopper)
        self.phases['fine_tuning'] = {'val_auc_before': round(before, 5),
                                      'best_val_auc': round(stopper.best, 5),
                                      'improved': bool(stopper.best > before),
                                      'val_auc_by_epoch': stopper.history[len(self.phases['feature_extraction']
                                                                              ['val_auc_by_epoch']):]}

    def _train(self, forward, groups, epochs, patience, tag, modules, stopper=None):
        """Epochs over the fit genomes in random batches; early stopping on validation AUC.

        A passed-in `stopper` carries over the best score and weights of an
        earlier stage, so a later stage is kept only if it beats it.
        """
        import torch
        p = self.params
        opt = torch.optim.AdamW(groups, weight_decay=p['weight_decay'])
        if stopper is None:
            stopper = EarlyStopping(patience)
        stopper.patience, stopper.bad = patience, 0
        B = p['batch_genomes']
        n_local = len(self.img)
        t0 = time.time()
        for epoch in range(1, epochs + 1):
            for m in modules:
                m.train()
            perm = self.rng.permutation(self.fit_genomes)
            rank = np.full(n_local, -1)
            rank[perm] = np.arange(len(perm))
            r = rank[self.g_tr]
            order = np.argsort(r, kind='stable')
            bounds = np.searchsorted(r[order], np.arange(0, len(perm) + B, B))
            total, seen = 0.0, 0
            for b in range(len(bounds) - 1):
                sel = order[bounds[b]:bounds[b + 1]]
                gb = perm[b * B:(b + 1) * B]
                if len(gb) < 2 or len(sel) == 0:      # batch norm needs two genomes
                    continue
                opt.zero_grad()
                logits = forward(torch.from_numpy(gb))
                row_logits = logits[torch.from_numpy(r[sel] - b * B), torch.from_numpy(self.d_tr[sel])]
                loss = self.loss_fn(row_logits, self.y_tr_t[torch.from_numpy(sel)])
                loss.backward()
                opt.step()
                total += loss.item() * len(sel)
                seen += len(sel)
            for m in modules:
                m.eval()
            val_auc = safe_auc(self.y_va, self._row_scores(forward, self.g_va, self.d_va))
            log_epoch(tag, epoch, total / max(seen, 1), val_auc, t0)
            if stopper.step(len(stopper.history) + 1, val_auc, self.net):
                break
        stopper.restore(self.net)
        return stopper

    def _row_scores(self, forward, g_local, drug, chunk=256):
        """Probability per row, scoring each genome once."""
        import torch
        genomes = np.unique(g_local)
        where = pd.Index(genomes).get_indexer(g_local)
        with torch.no_grad():
            logits = torch.cat([forward(torch.from_numpy(genomes[s:s + chunk]))
                                for s in range(0, len(genomes), chunk)]).numpy()
        known = drug >= 0
        out = np.full(len(drug), self.prior_logit, dtype=np.float64)
        out[known] = logits[where[known], drug[known]]
        return 1 / (1 + np.exp(-out))

    # ── prediction ───────────────────────────────────────────────────────
    def predict_proba(self, X):
        import torch
        if not hasattr(self, '_counts'):
            self._load_cache()
        pos = self._genome_pos(X)
        drug = self._drug_codes(X)
        out = np.full(len(X), 1 / (1 + np.exp(-self.prior_logit)))
        ok = pos >= 0
        if not ok.any():
            return out
        genomes = np.unique(pos[ok])
        self.net.eval()
        scores = []
        for s in range(0, len(genomes), 256):
            img, extra = self._inputs(genomes[s:s + 256])
            with torch.no_grad():
                scores.append(self.net(img, extra).numpy())
        logits = np.concatenate(scores)
        where = pd.Index(genomes).get_indexer(pos[ok])
        d = drug[ok]
        z = np.full(len(d), self.prior_logit)
        z[d >= 0] = logits[where[d >= 0], d[d >= 0]]
        out[ok] = 1 / (1 + np.exp(-z))
        return out

    def save(self, path):
        import torch
        torch.save({'state_dict': self.net.state_dict(), 'params': self.params, 'drugs': self.drugs,
                    'img_mean': self.img_mean, 'img_sd': self.img_sd, 'extra_mean': self.extra_mean,
                    'extra_sd': self.extra_sd, 'prior_logit': self.prior_logit,
                    'input': 'FCGR of 6-mer frequencies, 64x64 (fcgr_images), + GC and log10 length'},
                   path + '.pt')

    @property
    def info(self):
        return {'kind': self.name, 'arch': self.params['arch'], 'params': self.params,
                'n_parameters': n_parameters(self.net) if self.net is not None else None,
                'n_antibiotic_outputs': len(getattr(self, 'drugs', [])), 'phases': self.phases}
