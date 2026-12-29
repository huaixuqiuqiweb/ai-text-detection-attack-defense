"""原理级检测器族（全部零样本/白盒代理）+ 一个监督式文体分类器。

对应关系：
  gltr_top10 / logrank  -> GLTR (Gehrmann et al., ACL 2019)
  perplexity / burstiness -> GPTZero 公开描述的两大统计量
  detectgpt             -> DetectGPT (Mitchell et al., ICML 2023)
  fast_detectgpt        -> Fast-DetectGPT (Bao et al., ICLR 2024) 条件曲率近似
  binoculars            -> Binoculars (Hans et al., ICML 2024) 双模型对比
  supervised            -> OpenAI RoBERTa / GPT-2 Output Detector 一类的训练式分类器
  watermark_kgw         -> 独立模块 watermark.py（不含在本 suite）

统一约定：分数越大越像 AI（由 metrics.calibrate_direction 在校准集上确定方向）。
"""
from __future__ import annotations

import numpy as np

from .language_model import NGramLM, BOS, UNK
from .utils import text_hash

PUNCT_TOKENS = {".", "!", "?", ",", ";", ":", "\"", "'", "-", "—", "(" , ")"}


class DetectorSuite:
    def __init__(self, lm: NGramLM, lm_aux: NGramLM | None = None, n_perturb: int = 5):
        self.lm = lm
        self.lm_aux = lm_aux or NGramLM(vocab_size=lm.V, order=2)
        self.n_perturb = n_perturb
        self._cache: dict[str, dict] = {}
        self.clf = None
        self.scaler = None
        self.feature_names: list[str] = []

    # ---------- 基础打分（带缓存，保证可复现） ----------
    def _base(self, tokens: list[str]) -> dict:
        key = text_hash(" ".join(tokens))
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        s = self.lm.score(tokens)
        self._cache[key] = s
        return s

    def _base_aux(self, tokens: list[str]) -> dict:
        return self.lm_aux.score(tokens)

    @staticmethod
    def _segments(s: dict, logp: np.ndarray) -> list[np.ndarray]:
        toks, segs, cur = s["tokens"], [], []
        for t, lp in zip(toks, logp):
            cur.append(lp)
            if t in {".", "!", "?"} and len(cur) >= 4:
                segs.append(np.array(cur)); cur = []
        if cur:
            segs.append(np.array(cur))
        if len(segs) < 3:  # 生成文本标点稀疏时退化为固定窗口
            segs = [logp[i:i + 20] for i in range(0, len(logp), 20) if len(logp[i:i + 20]) >= 4]
        return segs

    # ---------- DetectGPT 的语义扰动（代理 T5/mT5 掩码填充） ----------
    def _perturb(self, tokens: list[str], seed: int) -> list[str]:
        rng = np.random.default_rng(seed)
        out = list(tokens)
        n = max(1, int(len(out) * 0.15))
        ids = self.lm.encode(out)
        hist = [1] * self.lm.order + ids
        for pos in rng.choice(len(out), size=n, replace=False):
            ctx = tuple(hist[pos:pos + self.lm.order])
            cands = [c for c in self.lm.top_candidates(ctx, 20)
                     if c not in (UNK, BOS) and c != out[pos] and c not in PUNCT_TOKENS]
            if cands:
                out[int(pos)] = str(rng.choice(cands))
        return out

    def detectgpt(self, tokens: list[str], seed: int) -> float:
        s = self._base(tokens)
        orig = float(s["logp"].sum())
        pert = []
        for k in range(self.n_perturb):
            p = self._perturb(tokens, seed + 1009 * k)
            pert.append(self.lm.logp_sum(p))
        pert = np.asarray(pert)
        sd = pert.std()
        return float((orig - pert.mean()) / (sd + 1e-6))

    # ---------- 文体特征（监督检测器） ----------
    def features(self, tokens: list[str]) -> dict:
        s = self._base(tokens)
        lp, rank = s["logp"], s["rank"]
        segs = self._segments(s, lp)
        burst = float(np.std([x.mean() for x in segs])) if segs else 0.0
        lens = [len(x) for x in segs]
        cv = float(np.std(lens) / (np.mean(lens) + 1e-6)) if lens else 0.0
        toks = tokens
        words = [w for w in toks if w not in PUNCT_TOKENS]
        f = {
            "mean_logp": float(lp.mean()),
            "std_logp": float(lp.std()),
            "mean_log_rank": float(np.log(rank + 1).mean()),
            "frac_top10": float((rank <= 10).mean()),
            "frac_top100": float((rank <= 100).mean()),
            "mean_entropy": float(s["entropy"].mean()),
            "oov_rate": float(s["oov_rate"]),
            "burstiness": burst,
            "sent_len_cv": cv,
            "type_token_ratio": float(len(set(words)) / max(1, len(words))),
            "punct_rate": float(sum(t in PUNCT_TOKENS for t in toks) / max(1, len(toks))),
            "mean_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
            "fast_detectgpt": float((lp - s["exp_logp"]).sum() /
                                    (np.sqrt(s["var_logp"].sum()) + 1e-6)),
        }
        return f

    def scores(self, tokens: list[str]) -> dict[str, float]:
        seed = int(text_hash(" ".join(tokens))[:8], 16)
        s = self._base(tokens)
        lp, rank = s["logp"], s["rank"]
        segs = self._segments(s, lp)
        burst = float(np.std([x.mean() for x in segs])) if segs else 0.0
        out = {
            "gltr_top10": float((rank <= 10).mean()),
            "logrank": -float(np.log(rank + 1).mean()),
            "perplexity": float(lp.mean()),
            "burstiness": -burst,
            "detectgpt": self.detectgpt(tokens, seed),
            "fast_detectgpt": float((lp - s["exp_logp"]).sum() /
                                    (np.sqrt(s["var_logp"].sum()) + 1e-6)),
        }
        try:
            aux = self._base_aux(tokens)
            cross = -float(lp.mean())
            denominator = -float(aux["exp_logp"].mean()) + 1e-6
            out["binoculars"] = cross / denominator
        except Exception:
            out["binoculars"] = 0.0
        if self.clf is not None:
            f = self.features(tokens)
            x = np.array([[f[k] for k in self.feature_names]])
            out["supervised"] = float(self.clf.decision_function(self.scaler.transform(x))[0])
        return out

    # ---------- 监督检测器训练（模拟训练式商用检测器） ----------
    def fit_supervised(self, rows: list[tuple[list[str], int]]) -> None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        fs = [self.features(t) for t, _ in rows]
        self.feature_names = list(fs[0].keys())
        X = np.array([[f[k] for k in self.feature_names] for f in fs])
        y = np.array([lab for _, lab in rows])
        self.scaler = StandardScaler().fit(X)
        try:
            self.clf = LogisticRegression(max_iter=2000, alpha=1.0, random_state=0)
        except TypeError:  # 兼容 sklearn < 1.10
            self.clf = LogisticRegression(max_iter=2000, C=1.0, random_state=0)
        self.clf.fit(self.scaler.transform(X), y)


DETECTOR_NAMES = ["gltr_top10", "logrank", "perplexity", "burstiness",
                  "detectgpt", "fast_detectgpt", "binoculars", "supervised"]
