"""Metrics and plots computed from real predictions."""
from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, log_loss, confusion_matrix, roc_curve,
                             classification_report)
import config

def compute_metrics(y_true, p_fake) -> dict:
    y_true = np.asarray(y_true); p = np.clip(np.asarray(p_fake, float), 1e-7, 1 - 1e-7)
    pred = (p >= 0.5).astype(int)
    out = {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "log_loss": log_loss(y_true, np.c_[1 - p, p], labels=[0, 1]),
    }
    out["roc_auc"] = roc_auc_score(y_true, p) if len(set(y_true.tolist())) == 2 else float("nan")
    return {k: float(v) for k, v in out.items()}


# ----------------------------------------------------------------------------- full metric set, calibration, uncertainty policy
def ece_score(y_true, p_fake, bins: int = 15) -> float:
    """Expected calibration error of the predicted-class confidence (0 = confidence equals accuracy)."""
    y = np.asarray(y_true); p = np.asarray(p_fake, float); pred = (p >= 0.5).astype(int); conf = np.maximum(p, 1 - p); ok = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)


def full_metrics(y_true, p_fake, thr: float = 0.5) -> dict:
    """Every metric reported by the scientific evaluation. Positive class = FAKE (1); sensitivity = recall of FAKE, specificity = recall of REAL."""
    y = np.asarray(y_true).astype(int); p = np.clip(np.asarray(p_fake, float), 1e-7, 1 - 1e-7); pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel(); two = len(set(y.tolist())) == 2
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    from sklearn.metrics import average_precision_score
    out = {"n": int(len(y)), "accuracy": (tp + tn) / len(y), "precision": tp / max(tp + fp, 1), "recall": sens, "sensitivity": sens, "specificity": spec, "f1": 2 * tp / max(2 * tp + fp + fn, 1),
           "balanced_accuracy": (sens + spec) / 2, "false_positive_rate": fp / max(fp + tn, 1), "false_negative_rate": fn / max(fn + tp, 1),
           "roc_auc": roc_auc_score(y, p) if two else float("nan"), "pr_auc": average_precision_score(y, p) if two else float("nan"),
           "brier": float(np.mean((p - y) ** 2)), "ece": ece_score(y, p), "log_loss": log_loss(y, np.c_[1 - p, p], labels=[0, 1]), "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)}
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    ph = k / n; d = 1 + z * z / n; c = (ph + z * z / (2 * n)) / d; h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def bootstrap_ci(y_true, p_fake, fn, n_boot: int = 400, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap 95 % interval of fn(y, p) (resampling images with replacement)."""
    rng = np.random.default_rng(seed); y = np.asarray(y_true); p = np.asarray(p_fake); v = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i].tolist())) == 2:
            v.append(fn(y[i], p[i]))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def fit_temperature(z, y_true) -> float:
    """Temperature scaling for a binary classifier: p_fake = sigmoid(z / T), z = logit_FAKE - logit_REAL. T minimises validation NLL (grid + refinement)."""
    z = np.asarray(z, float); y = np.asarray(y_true, float)
    def nll(t):
        q = np.clip(1 / (1 + np.exp(-z / t)), 1e-7, 1 - 1e-7); return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    grid = np.logspace(-1, 1.3, 240); t = grid[int(np.argmin([nll(g) for g in grid]))]
    fine = np.linspace(t * 0.9, t * 1.1, 61); return float(fine[int(np.argmin([nll(g) for g in fine]))])


def apply_temperature(z, t: float = 1.0):
    return 1 / (1 + np.exp(-np.asarray(z, float) / t))


def select_thresholds(y_val, p_val, max_fpr: float = 0.05, max_fnr: float = 0.05) -> dict:
    """Three-outcome policy chosen on VALIDATION data only:
       FAKE      if P(FAKE) >= t_fake : lowest cut-off at which at most `max_fpr` of genuine images would be called FAKE
       REAL      if P(FAKE) <= t_real : highest cut-off at which at most `max_fnr` of fake images would be called REAL
       UNCERTAIN otherwise. When the two constraints cannot both hold (t_real >= t_fake) the policy collapses to the single F1-optimal threshold."""
    y = np.asarray(y_val).astype(int); p = np.asarray(p_val, float)
    real_p, fake_p = np.sort(p[y == 0]), np.sort(p[y == 1])
    up, down = (lambda v: float(np.ceil(v * 1e4) / 1e4)), (lambda v: float(np.floor(v * 1e4) / 1e4))      # rounding never loosens a budget
    k_fp, k_fn = int(np.floor(max_fpr * len(real_p))), int(np.floor(max_fnr * len(fake_p)))
    # FAKE needs P >= t_fake: choose the smallest t with at most k_fp genuine images at or above it (strict guarantee on the validation data)
    t_fake = up(np.nextafter(real_p[len(real_p) - k_fp - 1], 1)) if len(real_p) > k_fp else 0.5
    # REAL needs P <= t_real: choose the largest t with at most k_fn fake images at or below it
    t_real = down(np.nextafter(fake_p[k_fn], 0)) if len(fake_p) > k_fn else 0.5
    cand = np.unique(np.round(p, 4)); f1s = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in cand]; t_f1 = float(cand[int(np.argmax(f1s))])
    collapsed = t_real >= t_fake
    if collapsed:
        t_real = t_fake = t_f1
    return {"t_real": round(float(t_real), 4), "t_fake": round(float(t_fake), 4), "max_fpr": max_fpr, "max_fnr": max_fnr, "collapsed_to_single_threshold": bool(collapsed),
            "f1_optimal_threshold": round(t_f1, 4), "selected_on": "validation split"}


def decide(p_fake: float, t_real: float, t_fake: float) -> str:
    """REAL / FAKE / UNCERTAIN from a (calibrated) P(FAKE). With t_real == t_fake there is no uncertain band."""
    if p_fake >= t_fake:
        return "FAKE"
    if p_fake <= t_real and t_real < t_fake or (t_real == t_fake and p_fake < t_fake):
        return "REAL"
    return "UNCERTAIN"


def policy_report(y_true, p_fake, t_real: float, t_fake: float) -> dict:
    """What the three-outcome policy does to genuine and fake images (rates are of ALL images in each class)."""
    y = np.asarray(y_true).astype(int); lab = np.array([decide(float(v), t_real, t_fake) for v in p_fake]); r, f = lab[y == 0], lab[y == 1]
    n_dec = int((lab != "UNCERTAIN").sum()); acc = float(np.mean([(l == "FAKE") == bool(t) for l, t in zip(lab, y) if l != "UNCERTAIN"])) if n_dec else float("nan")
    return {"coverage": n_dec / len(y), "uncertain_rate": 1 - n_dec / len(y), "accuracy_on_decided": acc,
            "genuine": {"called_REAL": float((r == "REAL").mean()), "called_FAKE (false positive)": float((r == "FAKE").mean()), "called_UNCERTAIN": float((r == "UNCERTAIN").mean()), "n": int(len(r))},
            "fake": {"called_FAKE": float((f == "FAKE").mean()), "called_REAL (false negative)": float((f == "REAL").mean()), "called_UNCERTAIN": float((f == "UNCERTAIN").mean()), "n": int(len(f))}}

def plot_confusion(y_true, p_fake, path, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, (np.asarray(p_fake) >= 0.5).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.2, 3.8)); ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], config.CLASSES); ax.set_yticks([0, 1], config.CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig); return cm

def plot_roc(y_true, p_fake, path):
    if len(set(np.asarray(y_true).tolist())) < 2: return None
    fpr, tpr, _ = roc_curve(y_true, p_fake)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.plot(fpr, tpr, label=f"AUC={roc_auc_score(y_true, p_fake):.3f}"); ax.plot([0, 1], [0, 1], "--", c="gray")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate"); ax.set_title("ROC Curve"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig); return (fpr, tpr)

def plot_history(hist: dict, path):
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4)); e = range(1, len(hist["train_loss"]) + 1)
    axs[0].plot(e, hist["train_loss"], label="train"); axs[0].plot(e, hist["val_loss"], label="val"); axs[0].set_title("Loss")
    axs[1].plot(e, hist["train_acc"], label="train"); axs[1].plot(e, hist["val_acc"], label="val"); axs[1].set_title("Accuracy")
    for a in axs: a.set_xlabel("Epoch"); a.legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)

def text_report(y_true, p_fake) -> str:
    return classification_report(y_true, (np.asarray(p_fake) >= 0.5).astype(int),
                                 labels=[0, 1], target_names=config.CLASSES, zero_division=0)
