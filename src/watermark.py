"""KGW 软红名单水印（Kirchenbauer et al., ICML 2023）的精确可运行实现。

生成：以「前一个 token + 私钥」为种子做伪随机划分，绿名单 logit 加 δ；
检测：无需模型，复现划分并对绿色 token 计数做单比例 z 检验。
"""
from __future__ import annotations

import hashlib

import numpy as np
from scipy.stats import norm


class KGWatermark:
    def __init__(self, vocab_size: int, gamma: float = 0.5, delta: float = 2.0,
                 key: str = "teacherdemo2026"):
        self.V = vocab_size
        self.gamma = gamma
        self.delta = delta
        self.key = key
        self.n_green = max(1, int(round(gamma * vocab_size)))
        self._mask_cache: dict[int, np.ndarray] = {}

    def green_mask(self, prev_token_id: int) -> np.ndarray:
        hit = self._mask_cache.get(prev_token_id)
        if hit is not None:
            return hit
        seed = int(hashlib.sha256(f"{self.key}|{prev_token_id}".encode()).hexdigest()[:12], 16)
        rng = np.random.default_rng(seed)
        mask = np.zeros(self.V, dtype=bool)
        mask[rng.choice(self.V, size=self.n_green, replace=False)] = True
        self._mask_cache[prev_token_id] = mask
        return mask

    def apply(self, dist: np.ndarray, prev_token_id: int) -> tuple[np.ndarray, np.ndarray]:
        mask = self.green_mask(prev_token_id)
        biased = dist * np.exp(self.delta * mask.astype(float))
        s = biased.sum()
        return (biased / s if s > 0 else dist), mask

    def detect(self, lm, tokens: list[str], z_threshold: float = 4.0) -> dict:
        ids = lm.encode(tokens)
        if len(ids) < 2:
            return {"z": 0.0, "p_value": 1.0, "green_hits": 0, "T": 0,
                    "green_rate": 0.0, "decision": False}
        # 生成时首个 token 的前驱是 <bos>(id=1)，保持一致
        prevs = [1] + ids[:-1]
        hits = 0
        for prev, cur in zip(prevs, ids):
            hits += int(bool(self.green_mask(prev)[cur]))
        T = len(ids)
        z = (hits - self.gamma * T) / np.sqrt(T * self.gamma * (1 - self.gamma))
        return {
            "z": float(z),
            "p_value": float(norm.sf(z)),
            "green_hits": int(hits),
            "T": int(T),
            "green_rate": float(hits / T),
            "decision": bool(z > z_threshold),
            "z_threshold": z_threshold,
        }
