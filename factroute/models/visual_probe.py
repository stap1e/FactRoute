"""Independent visual probes (spec §12.1): frozen features -> linear/MLP head.

The probe NEVER touches the backbone (frozen by construction — we only read
cached features), trains on train-split features only, selects on val, and
supports out-of-fold predictions on the train set so learning-state estimates
(§14.1) are not inflated by probe overfitting.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold


class LinearProbe:
    sklearn = True

    def __init__(self, C_=1.0, max_iter=1000, seed=2026):
        self.clf = LogisticRegression(C=C_, max_iter=max_iter, random_state=seed)

    def fit(self, X, y):
        self.clf.fit(np.asarray(X), np.asarray(y))
        return self

    def predict(self, X):
        return self.clf.predict(np.asarray(X))

    def predict_proba(self, X):
        return self.clf.predict_proba(np.asarray(X))


class MLPProbe(nn.Module):
    def __init__(self, in_dim, n_classes, hidden=256, lr=1e-3, epochs=50, seed=2026):
        super().__init__()
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, n_classes))
        self.lr, self.epochs = lr, epochs

    def fit(self, X, y, verbose=False):
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        y = torch.as_tensor(np.asarray(y), dtype=torch.long)
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr)
        self.train()
        for _ep in range(self.epochs):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(self.net(X), y)
            loss.backward()
            opt.step()
            if verbose:
                print(f"probe loss {loss.item():.4f}")
        self.eval()
        return self

    def predict(self, X):
        with torch.no_grad():
            X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
            return self.net(X).argmax(-1).numpy()


def out_of_fold_predictions(X, y, make_probe, n_splits=5, seed=2026):
    """OOF predictions on the TRAIN set (probe overfit guard, spec §12.1)."""
    X, y = np.asarray(X), np.asarray(y)
    if len(set(y.tolist())) < 2 or len(X) < n_splits * 2:
        return None      # not enough class balance for OOF; caller must handle
    oof = np.full(len(y), -1)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in kf.split(X):
        probe = make_probe().fit(X[tr], y[tr])
        oof[te] = probe.predict(X[te])
    return oof
