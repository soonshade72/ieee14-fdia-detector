import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


def chronological_split(Z: np.ndarray, y: np.ndarray, train_frac: float = 0.70):
    """
    Splits time-series measurements chronologically and fits StandardScaler
    strictly on benign training samples to avoid test or attack leakage.

    Returns:
        X_benign_tr_norm: normalized benign training snapshots
        X_te_norm:        normalized test snapshots (benign + attacked)
        y_te:             binary ground-truth labels for the test split
        split_idx:        row index where the test split begins
    """
    if not (0.1 <= train_frac < 1.0):
        raise ValueError(f"train_frac must be in [0.1, 1.0), got {train_frac}")

    split_idx = int(len(Z) * train_frac)
    if split_idx < 1 or split_idx >= len(Z):
        raise ValueError(f"Invalid split_idx={split_idx} for dataset length={len(Z)}")

    Z_tr, y_tr = Z[:split_idx], y[:split_idx]
    Z_te, y_te = Z[split_idx:], y[split_idx:]

    benign_tr = Z_tr[y_tr == 0]
    if len(benign_tr) == 0:
        raise ValueError("No benign snapshots found in the training split.")

    scaler = StandardScaler()
    scaler.fit(benign_tr)

    return scaler.transform(benign_tr), scaler.transform(Z_te), y_te, split_idx


def evaluate_scores(
    name: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    target_fpr: float = 0.05,
    ref_scores: np.ndarray | None = None,
) -> dict:
    """
    Computes ROC-AUC and thresholded classification metrics.

    The alarm threshold is the (1 - target_fpr) quantile of `ref_scores`, which should be
    scores of held-out BENIGN data that is not part of the test set (a deployable
    threshold). If `ref_scores` is None, the threshold falls back to the benign test
    scores, which uses test labels and is optimistic; avoid that for reported results.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)

    if len(np.unique(y_true)) < 2:
        roc = float("nan")
    else:
        roc = float(roc_auc_score(y_true, scores))

    if ref_scores is not None and len(ref_scores) > 0:
        thresh = float(np.quantile(np.asarray(ref_scores, dtype=np.float64), 1.0 - target_fpr))
    else:
        benign_scores = scores[y_true == 0]
        if len(benign_scores) > 0:
            thresh = float(np.quantile(benign_scores, 1.0 - target_fpr))
        else:
            thresh = float(np.median(scores))

    preds = (scores >= thresh).astype(np.int64)
    actual_fpr = (
        float(np.mean(preds[y_true == 0] == 1))
        if np.any(y_true == 0)
        else float("nan")
    )

    return {
        "detector": name,
        "roc_auc": round(roc, 4) if not np.isnan(roc) else None,
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "fpr": round(actual_fpr, 4) if not np.isnan(actual_fpr) else None,
    }
