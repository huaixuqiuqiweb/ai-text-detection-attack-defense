"""可复现的代理语言模型（词级插值 n-gram）。

用途：
1) 作为「生成侧代理 LLM」：按 temperature / top-k / KGW 水印偏置采样出机器文本；
2) 作为「检测侧白盒评分模型」：为 GLTR / DetectGPT / Fast-DetectGPT / Binoculars
   等零样本方法提供 token 概率、排名与局部曲率所需的概率分布。

边界声明：它不是 Transformer 大模型，本仓库所有定量结论仅针对「统计检测机制，
与改写攻击的相互作用」，绝对数值不可外推到商用 LLM。使用同一模型做生成与评分，
属于对检测器最有利的白盒上界设定。
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .utils import tokenize

UNK = "<unk>"
BOS = "<bos>"


class NGramLM:
    def __init__(self, vocab_size: int = 6000, order: int = 3, alpha: float = 0.08,
                 max_train_tokens: int = 240000, cache_size: int = 60000):
        self.V = vocab_size
        self.order = order
        self.alpha = alpha
        self.max_train_tokens = max_train_tokens
        self.cache_size = cache_size
        self.lambdas = np.array([0.50, 0.28, 0.15, 0.07][:order + 1], dtype=float)
        self.lambdas /= self.lambdas.sum()
        self.id2w: list[str] = []
        self.w2id: dict[str, int] = {}
        self.counts: dict[int, dict[tuple, dict[int, int]]] = {}
        self.ctx_total: dict[int, dict[tuple, int]] = {}
        self.uni_pdf: np.ndarray | None = None
        self._cache: dict[tuple, np.ndarray] = {}

    # ---------- 训练 ----------
    def fit(self, texts: list[str] | list[list[str]]) -> "NGramLM":
        counter: Counter = Counter()
        seqs: list[list[str]] = []
        used = 0
        for t in texts:
            toks = tokenize(t) if isinstance(t, str) else list(t)
            if not toks:
                continue
            seqs.append(toks)
            counter.update(toks)
            used += len(toks)
            if used >= self.max_train_tokens:
                break
        words = [w for w, _ in counter.most_common(self.V - 2)]
        self.id2w = [UNK, BOS] + words
        self.w2id = {w: i for i, w in enumerate(self.id2w)}
        self.V = len(self.id2w)

        enc = [[self.w2id.get(w, 0) for w in s] for s in seqs]
        for k in range(1, self.order + 2):  # n-gram 长度 1..order+1
            ng: dict[tuple, dict[int, int]] = defaultdict(dict)
            tot: dict[tuple, int] = defaultdict(int)
            for seq in enc:
                padded = [1] * (k - 1) + seq
                for i in range(len(padded) - k + 1):
                    gram = tuple(padded[i:i + k])
                    ctx, w = gram[:-1], gram[-1]
                    ng[ctx][w] = ng[ctx].get(w, 0) + 1
                    tot[ctx] += 1
            self.counts[k] = dict(ng)
            self.ctx_total[k] = dict(tot)
        uni = np.zeros(self.V, dtype=float)
        for w, c in self.counts[1][()].items():
            uni[w] = c
        self.uni_pdf = (uni + self.alpha) / (uni.sum() + self.alpha * self.V)
        self._cache.clear()
        return self

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.w2id.get(w, 0) for w in tokens]

    # ---------- 概率分布 ----------
    def dist(self, ctx: tuple | list) -> np.ndarray:
        key = tuple(ctx[-self.order:])
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        p = np.zeros(self.V, dtype=float)
        for li, k in enumerate(range(self.order + 1, 0, -1)):
            sub = key[-(k - 1):] if k > 1 else ()
            c = self.counts[k].get(sub)
            lam = self.lambdas[li]
            if c:
                denom = self.ctx_total[k][sub] + self.alpha * self.V
                ids = np.fromiter(c.keys(), dtype=np.int64)
                vals = np.fromiter(c.values(), dtype=float)
                p[ids] += lam * vals / denom
                p += lam * self.alpha / denom
            else:
                p += lam * self.uni_pdf
        p /= p.sum()
        if len(self._cache) < self.cache_size:
            self._cache[key] = p
        return p

    def top_candidates(self, ctx: tuple | list, k: int = 12) -> list[str]:
        d = self.dist(ctx)
        ids = np.argsort(-d)[:k]
        return [self.id2w[i] for i in ids]

    # ---------- 打分（所有检测器共享） ----------
    def score(self, tokens: list[str]) -> dict:
        ids = self.encode(tokens)
        pad = [1] * self.order
        hist = pad + ids
        n = len(ids)
        logp = np.zeros(n); rank = np.zeros(n); p_obs = np.zeros(n)
        ent = np.zeros(n); exp_lp = np.zeros(n); var_lp = np.zeros(n)
        for t in range(n):
            d = self.dist(tuple(hist[t:t + self.order]))
            ld = np.log(d + 1e-12)
            po = d[ids[t]]
            p_obs[t] = po
            logp[t] = np.log(po + 1e-12)
            rank[t] = 1 + int((d > po + 1e-15).sum())
            ent[t] = -(d * ld).sum()
            m = (d * ld).sum()
            exp_lp[t] = m
            var_lp[t] = (d * (ld - m) ** 2).sum()
        return {
            "tokens": tokens,
            "ids": ids,
            "logp": logp,
            "rank": rank,
            "p_obs": p_obs,
            "entropy": ent,
            "exp_logp": exp_lp,
            "var_logp": var_lp,
            "oov_rate": float(np.mean(np.array(ids) == 0)),
        }

    def logp_sum(self, tokens: list[str]) -> float:
        """只算对数似然和（DetectGPT 扰动评分的快速路径，跳过 rank/熵/方差）。"""
        ids = self.encode(tokens)
        hist = [1] * self.order + ids
        total = 0.0
        for t in range(len(ids)):
            d = self.dist(tuple(hist[t:t + self.order]))
            total += float(np.log(d[ids[t]] + 1e-12))
        return total

    # ---------- 采样生成 ----------
    def generate(self, prefix: list[str], n_tokens: int, temperature: float = 0.9,
                 topk: int = 40, rng: np.random.Generator | None = None,
                 watermark=None) -> tuple[list[str], dict]:
        rng = rng or np.random.default_rng()
        hist = [1] * self.order + self.encode(prefix)
        out: list[str] = []
        green_hits, green_total = 0, 0
        for _ in range(n_tokens):
            d = self.dist(tuple(hist[-self.order:])).copy()
            # 特殊符号不作为可生成 token，避免 <unk>/<bos> 污染分布
            d[0] = 0.0
            d[1] = 0.0
            prev = hist[-1]
            mask = None
            if watermark is not None:
                d, mask = watermark.apply(d, prev)
            if temperature != 1.0:
                d = np.power(np.clip(d, 1e-12, None), 1.0 / temperature)
            if topk and topk < self.V:
                idx = np.argpartition(-d, topk)[:topk]
                keep = np.zeros(self.V, dtype=bool); keep[idx] = True
                d = np.where(keep, d, 0.0)
            s = d.sum()
            if s <= 0:
                d = self.uni_pdf.copy(); s = d.sum()
            d = d / s
            w = int(rng.choice(self.V, p=d))
            out.append(self.id2w[w])
            if mask is not None:
                green_total += 1
                green_hits += int(bool(mask[w]))
            hist.append(w)
        return out, {"green_hits": green_hits, "green_total": green_total}
