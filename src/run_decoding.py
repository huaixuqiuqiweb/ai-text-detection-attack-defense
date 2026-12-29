"""E5 · 多解码配置（代理"不同模型/不同生成策略"）的分别检测实验。

对同一批人类测试样本，分别用 5 种解码配置生成的机器文本评测 8 个检测器，
阈值与方向沿用 E1 校准参数，不做任何重新校准——用于观察"换一个源模型/解码策略"
后检测器性能的漂移（模型错配 / 领域漂移的可复现代理）。

运行： python -m src.run_decoding
"""
from __future__ import annotations

import json
import time

import numpy as np

from .detectors import DETECTOR_NAMES
from .metrics import roc_auc
from .run_experiment import Experiment
from .utils import paths, save_csv, save_json, text_hash

CONFIGS = [
    ("D1_T0.7_k40", 0.7, 40, "低温 0.7 / top-k 40（最规整）"),
    ("D2_T0.9_k40", 0.9, 40, "基线 0.9 / top-k 40（与 E1 同源）"),
    ("D3_T1.2_k40", 1.2, 40, "高温 1.2 / top-k 40（更像人）"),
    ("D4_T0.9_k10", 0.9, 10, "窄采样 0.9 / top-k 10"),
    ("D5_T0.9_k0", 0.9, 0, "全词表采样 0.9 / 无截断"),
]


def main():
    t0 = time.time()
    P = paths()
    ex = Experiment(quick=False).build()
    calib = json.load(open(P["results"] / "E1_metrics.json", encoding="utf-8"))["calibration"]
    ex.calib = calib
    print(f"[{time.time()-t0:.1f}s] 复用 E1 校准参数，开始 E5", flush=True)
    # 复用与 E1 相同的监督分类器训练设定
    rows, summary = [], []
    human = ex.human
    for name, temp, topk, desc in CONFIGS:
        rng = np.random.default_rng(int(text_hash(name)[:12], 16))
        gen = [ex.lm.generate(ex.ai[i % len(ex.ai)][:8], 200, temp, topk, rng=rng)[0]
               for i in range(60)]
        for lab, group, tag in [(0, human, "human"), (1, gen, name)]:
            for i, t in enumerate(group):
                sc = ex.scores(t)
                for d in DETECTOR_NAMES:
                    v = sc[d]
                    v = -v if calib[d]["flip"] else v
                    rows.append({"config": name if lab else "human_ref",
                                 "config_desc": desc if lab else "人类测试样本",
                                 "detector": d, "sample": f"{tag}_{i:03d}",
                                 "label": lab, "score": round(float(v), 6),
                                 "thr_5pct": calib[d]["thr_5pct"]})
        for d in DETECTOR_NAMES:
            r = [x for x in rows if x["config"] == name and x["detector"] == d]
            h = [x for x in rows if x["config"] == "human_ref" and x["detector"] == d]
            ai = np.array([x["score"] for x in r], float)
            hs = np.array([x["score"] for x in h], float)
            y = np.r_[np.ones(len(ai)), np.zeros(len(hs))]
            s = np.r_[ai, hs]
            summary.append({"config": name, "config_desc": desc, "detector": d,
                            "auroc": round(roc_auc(y, s), 4),
                            "tpr_at_fixed_5pct_thr": round(float((ai > calib[d]["thr_5pct"]).mean()), 4),
                            "mean_ai_score": round(float(ai.mean()), 4)})
        print(f"[{time.time()-t0:.1f}s]   {name} 完成", flush=True)
    save_csv(rows, P["results"] / "E5_decoding_scores.csv")
    save_csv(summary, P["results"] / "E5_decoding_summary.csv")
    save_json({"configs": [{"name": n, "temperature": t, "topk": k, "desc": d}
                           for n, t, k, d in CONFIGS],
               "policy": "方向/阈值沿用 E1，不重校准；人类参考组固定为同一批 80 条",
               "summary": summary}, P["results"] / "E5_decoding_summary.json")
    print(f"[{time.time()-t0:.1f}s] E5 完成", flush=True)


if __name__ == "__main__":
    main()
