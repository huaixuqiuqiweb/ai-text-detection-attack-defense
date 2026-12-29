"""评估指标：AUROC、TPR@固定FPR、混淆矩阵、语义保真度代理、bootstrap 置信区间。"""
from __future__ import annotations

import numpy as np

PUNCT = set(".,;:!?()\"'-")


def _binary(y):
    return np.asarray(y, dtype=int)


def roc_auc(y, scores) -> float:
    """Mann-Whitney U 形式的 AUROC，无 sklearn 依赖。"""
    y = _binary(y); s = np.asarray(scores, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order), dtype=float)
    allv = np.concatenate([pos, neg])
    sorted_v = allv[order]
    i = 0
    while i < len(sorted_v):
        j = i
        while j + 1 < len(sorted_v) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    auc = (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    return float(auc)


def calibrate_direction(y, scores) -> tuple[list[float], int]:
    """用校准集确定分数方向（越大越像 AI），返回 (校准后分数, 是否翻转)。"""
    y = _binary(y); s = np.asarray(scores, dtype=float)
    flip = 0
    if len(s[y == 1]) and len(s[y == 0]) and s[y == 1].mean() < s[y == 0].mean():
        s = -s
        flip = 1
    return s.tolist(), flip


def threshold_at_fpr(y, scores, fpr: float = 0.05) -> float:
    """阈值取人类(负类)分数的 1-fpr 分位数。"""
    y = _binary(y); s = np.asarray(scores, dtype=float)
    neg = s[y == 0]
    return float(np.quantile(neg, 1 - fpr)) if len(neg) else 0.0


def tpr_at_fpr(y, scores, fpr: float = 0.05) -> tuple[float, float]:
    thr = threshold_at_fpr(y, scores, fpr)
    s = np.asarray(scores, dtype=float)
    pos = s[_binary(y) == 1]
    return (float((pos > thr).mean()) if len(pos) else 0.0), thr


def confusion(y, scores, thr: float) -> dict:
    y = _binary(y); s = np.asarray(scores, dtype=float)
    pred = s > thr
    return {
        "tp": int(((pred == 1) & (y == 1)).sum()),
        "fp": int(((pred == 1) & (y == 0)).sum()),
        "tn": int(((pred == 0) & (y == 0)).sum()),
        "fn": int(((pred == 0) & (y == 1)).sum()),
    }


def ngrams(toks: list[str], n: int = 3) -> set:
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def fidelity(original: list[str], attacked: list[str]) -> dict:
    """保真度代理：词集合 Jaccard + 3-gram 重合率（不是语义相似度，见 docs/02）。"""
    a, b = set(original), set(attacked)
    jac = len(a & b) / len(a | b) if a | b else 0.0
    ga, gb = ngrams(original), ngrams(attacked)
    ov = len(ga & gb) / len(ga) if ga else 0.0
    return {"jaccard": float(jac), "trigram_recall": float(ov),
            "len_ratio": float(len(attacked) / max(1, len(original)))}


def bootstrap_auc(y, scores, n_boot: int = 400, seed: int = 7) -> tuple[float, float]:
    y = _binary(y); s = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(roc_auc(y[idx], s[idx]))
    if not vals:
        return float(roc_auc(y, s)), float(roc_auc(y, s))
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))
