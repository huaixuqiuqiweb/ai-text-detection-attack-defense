"""主实验：一键复现 4 组对照实验，产出 results/ 下全部原始数据。

  E1 基线检测能力（8 个检测器 × 人类/机器文本）
  E2 规避手段对照（10 种条件 × AI 文本与人类文本，含语义保真度）
  E3 水印识别与水印伪造（KGW z 检验、规避攻击下的 z 衰减、spoofing）
  E4 误报偏见分层（按词汇复杂度分层的人类文本误报差异）

运行： python -m src.run_experiment           # 全量
       python -m src.run_experiment --quick  # 冒烟（样本缩减）
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

import numpy as np

from .attacks import ATTACK_LABELS, apply_attack
from .corpus import CN_AI_DEMO, CN_HUMAN_DEMO, build_samples, save_samples
from .detectors import DETECTOR_NAMES, DetectorSuite
from .language_model import NGramLM
from .metrics import (bootstrap_auc, calibrate_direction, confusion, fidelity,
                      roc_auc, threshold_at_fpr, tpr_at_fpr)
from .utils import paths, save_csv, save_json, set_seed, text_hash, tokenize
from .watermark import KGWatermark

ATTACKS = ["A0_original", "A1_lexical", "A2_syntax", "A3_surface",
           "A4_burstiness", "A5_recursive_r1", "A5_recursive_r2",
           "A5_recursive_r3", "A5_recursive_r5", "A6_style_prompt"]

# 攻击名 -> apply_attack 使用的注册名
def attack_key(name: str) -> str:
    return name.split("_r")[0] + ("_recursive" if name.startswith("A5") else "") \
        if name.startswith("A5") else name


def _rng_for(*parts) -> np.random.Generator:
    seed = int(text_hash("|".join(str(p) for p in parts))[:12], 16)
    return np.random.default_rng(seed)


class Experiment:
    def __init__(self, quick: bool = False):
        self.quick = quick
        self.n_human = 40 if quick else 120
        self.n_ai = 40 if quick else 120
        self.n_train = 12 if quick else 40
        self.n_perturb = 3 if quick else 4
        self.P = paths()
        self.rows_long: list[dict] = []
        self.t0 = time.time()
        self._score_cache: dict[str, dict] = {}

    def log(self, msg: str):
        print(f"[{time.time() - self.t0:6.1f}s] {msg}", flush=True)

    # ---------------- 构建 ----------------
    def build(self):
        set_seed()
        human, train_texts, prefixes, paras = build_samples(n_human=self.n_human)
        self.log(f"语料段落 {len(paras)}，人类样本 {len(human)}，训练段落 {len(train_texts)}")
        self.lm = NGramLM(vocab_size=6000, order=3).fit(train_texts)
        self.lm_aux = NGramLM(vocab_size=6000, order=2).fit(train_texts)
        assert self.lm.id2w == self.lm_aux.id2w, "双模型词表必须一致"
        self.wm = KGWatermark(self.lm.V, gamma=0.5, delta=2.0)
        self.suite = DetectorSuite(self.lm, self.lm_aux, n_perturb=self.n_perturb)
        self.log(f"代理 LM 词表 {self.lm.V}，4-gram 上下文 {len(self.lm.counts[4])}")

        rng = np.random.default_rng(20261229)
        human_tok = [tokenize(h["text"])[:200] for h in human]
        # 机器文本：同一代理 LM 的温度/top-k 采样（白盒上界设定）
        ai_tok = [self.lm.generate(prefixes[i % len(prefixes)], 200, 0.9, 40,
                                   rng=rng)[0] for i in range(self.n_ai)]
        wm_tok = [self.lm.generate(prefixes[(i + 7) % len(prefixes)], 200, 0.9, 40,
                                   rng=_rng_for("wm", i), watermark=self.wm)[0]
                  for i in range(self.n_ai)]

        # 监督检测器：训练/测试隔离
        tr_h, tr_a = human_tok[:self.n_train], ai_tok[:self.n_train]
        self.suite.fit_supervised([(t, 0) for t in tr_h] + [(t, 1) for t in tr_a])
        self.log(f"监督检测器已训练（{2 * self.n_train} 条，与测试集隔离）")

        self.human, self.ai, self.wm_tok = human_tok[self.n_train:], ai_tok[self.n_train:], wm_tok
        self.H = len(self.human)
        self.A = len(self.ai)
        self.log(f"测试集：人类 {self.H}，机器 {self.A}，水印 {len(self.wm_tok)}")

        save_samples({
            "meta": {
                "created": "2026-12-29", "seed": 20261229,
                "human_source": "Project Gutenberg 公版书（训练/测试段落隔离）",
                "machine_source": "NGramLM(order=3) 温度0.9/top-k40 采样，代理 LLM",
                "watermark": "KGW gamma=0.5 delta=2.0 key=teacherdemo2026",
                "representation": "小写词级 token 序列（去排版），中文演示样本除外",
                "quick": self.quick,
            },
            "human_test": [" ".join(t) for t in self.human],
            "ai_test": [" ".join(t) for t in self.ai],
            "watermark_test": [" ".join(t) for t in self.wm_tok],
            "cn_human_demo": CN_HUMAN_DEMO,
            "cn_ai_demo": CN_AI_DEMO,
        })
        return self

    def scores(self, toks: list[str]) -> dict:
        key = text_hash(" ".join(toks))
        hit = self._score_cache.get(key)
        if hit is None:
            hit = self.suite.scores(toks)
            self._score_cache[key] = hit
        return hit

    # ---------------- E1 ----------------
    def e1(self):
        self.log("E1 基线检测能力 ...")
        rows = []
        for lab, group, name in [(0, self.human, "human"), (1, self.ai, "ai")]:
            for i, t in enumerate(group):
                sc = self.scores(t)
                rows.append({"sample": f"{name}_{i:03d}", "label": lab,
                             "group": name, **{d: sc[d] for d in DETECTOR_NAMES}})
        calib, metrics = {}, {}
        for d in DETECTOR_NAMES:
            raw = [r[d] for r in rows]
            y = [r["label"] for r in rows]
            s, flip = calibrate_direction(y, raw)
            for r, v in zip(rows, s):
                r[d] = v
            auc = roc_auc(y, s)
            lo, hi = bootstrap_auc(y, s, n_boot=200 if not self.quick else 60)
            t1, thr1 = tpr_at_fpr(y, s, 0.01)
            t5, thr5 = tpr_at_fpr(y, s, 0.05)
            calib[d] = {"flip": flip, "thr_1pct": thr1, "thr_5pct": thr5}
            metrics[d] = {"auroc": auc, "auroc_ci95": [lo, hi],
                          "tpr_at_1pct_fpr": t1, "tpr_at_5pct_fpr": t5,
                          "fpr_realised": float(np.mean(np.array(s)[np.array(y) == 0] > thr5)),
                          "confusion_at_5pct": confusion(y, s, thr5),
                          "mean_human": float(np.mean(np.array(s)[np.array(y) == 0])),
                          "mean_ai": float(np.mean(np.array(s)[np.array(y) == 1])),
                          "direction_flipped": flip}
        save_csv(rows, self.P["results"] / "E1_baseline.csv")
        save_json({"calibration": calib, "metrics": metrics,
                   "n_human": self.H, "n_ai": self.A},
                  self.P["results"] / "E1_metrics.json")
        self.calib = calib
        self.log("E1 完成：" + ", ".join(f"{d}={metrics[d]['auroc']:.3f}" for d in DETECTOR_NAMES[:4]))
        return self

    # ---------------- E2 ----------------
    def e2(self):
        self.log("E2 规避手段对照实验 ...")
        long_rows, fid_rows = [], []
        for attack in ATTACKS:
            key = attack_key(attack)
            rounds = int(attack[-1]) if attack.startswith("A5") else 0
            for lab, group, gname in [(1, self.ai, "ai"), (0, self.human, "human")]:
                for i, t in enumerate(group):
                    seed = int(text_hash(f"{attack}|{gname}|{i}")[:12], 16)
                    x = apply_attack(key, t, self.lm, seed=seed, rounds=rounds,
                                     strength=0.45)
                    sc = self.scores(x)
                    f = fidelity(t, x)
                    sid = f"{gname}_{i:03d}"
                    for d in DETECTOR_NAMES:
                        v = sc[d]
                        v = -v if self.calib[d]["flip"] else v
                        long_rows.append({"attack": attack, "detector": d,
                                          "sample": sid, "label": lab,
                                          "score": round(float(v), 6),
                                          "thr_5pct": self.calib[d]["thr_5pct"]})
                    fid_rows.append({"attack": attack, "sample": sid, "label": lab,
                                     "orig_len": len(t), "new_len": len(x),
                                     **{k: round(v, 4) for k, v in f.items()}})
            self.log(f"  {attack} ({ATTACK_LABELS[attack]}) 完成")
        save_csv(long_rows, self.P["results"] / "E2_attack_scores.csv")
        save_csv(fid_rows, self.P["results"] / "E2_fidelity.csv")

        by = defaultdict(lambda: defaultdict(list))
        for r in long_rows:
            by[(r["attack"], r["detector"])][r["label"]].append(r["score"])
        summary = []
        for attack in ATTACKS:
            for d in DETECTOR_NAMES:
                ai_s = np.array(by[(attack, d)][1], dtype=float)
                h_s = np.array(by[(attack, d)][0], dtype=float)
                y = np.r_[np.ones(len(ai_s)), np.zeros(len(h_s))]
                s = np.r_[ai_s, h_s]
                thr = self.calib[d]["thr_5pct"]
                base_ai = np.array(by[("A0_original", d)][1], dtype=float)
                summary.append({
                    "attack": attack, "attack_label": ATTACK_LABELS[attack],
                    "detector": d,
                    "auroc": round(roc_auc(y, s), 4),
                    "tpr_at_fixed_5pct_thr": round(float((ai_s > thr).mean()), 4),
                    "fpr_human_same_attack": round(float((h_s > thr).mean()), 4),
                    "mean_ai_score": round(float(ai_s.mean()), 4),
                    "delta_score_vs_original": round(float(ai_s.mean() - base_ai.mean()), 4),
                    "detection_drop_vs_original": round(
                        float((base_ai > thr).mean() - (ai_s > thr).mean()), 4),
                })
        fid_by = defaultdict(list)
        for r in fid_rows:
            if r["label"] == 1:
                fid_by[r["attack"]].append(r)
        for r in summary:
            fs = fid_by[r["attack"]]
            r["jaccard"] = round(float(np.mean([x["jaccard"] for x in fs])), 4)
            r["trigram_recall"] = round(float(np.mean([x["trigram_recall"] for x in fs])), 4)
            r["len_ratio"] = round(float(np.mean([x["len_ratio"] for x in fs])), 4)
        save_csv(summary, self.P["results"] / "E2_summary.csv")
        save_json({"attacks": ATTACKS, "attack_labels": ATTACK_LABELS,
                   "fixed_threshold_policy": "阈值在 E1 人类原始文本上校准，攻击后不重校准",
                   "summary": summary}, self.P["results"] / "E2_summary.json")
        self.log(f"E2 完成：{len(long_rows)} 条分数记录，{len(summary)} 组汇总")
        return self

    # ---------------- E3 ----------------
    def spoof(self, toks: list[str], strength: float = 0.45) -> list[str]:
        """水印伪造（欺骗攻击）：把人类文本的词换成绿名单内、上下文合理的词。
        对应 Sadasivan et al. 2023 的 spoofing attack：无需白盒访问即可推断水印签名。"""
        out = list(toks)
        rng = _rng_for("spoof", text_hash(" ".join(toks)))
        for pos in range(1, len(out)):
            if rng.random() > strength:
                continue
            prev = self.lm.encode(out)[pos - 1]
            mask = self.wm.green_mask(prev)
            cur_id = self.lm.w2id.get(out[pos], 0)
            if mask[cur_id]:
                continue
            hist = [1] * self.lm.order + self.lm.encode(out)
            cands = self.lm.top_candidates(tuple(hist[pos:pos + self.lm.order]), 40)
            green = [c for c in cands if c not in ("<unk>", "<bos>")
                     and c not in {".", "!", "?", ",", ";", ":", "\"", "'"}
                     and mask[self.lm.w2id.get(c, 0)]]
            if green:
                out[pos] = str(rng.choice(green))
        return out

    def e3(self):
        self.log("E3 水印识别与伪造 ...")
        rows = []
        groups = [("watermarked", self.wm_tok), ("ai_unwatermarked", self.ai),
                  ("human", self.human)]
        for gname, group in groups:
            for i, t in enumerate(group):
                r = self.wm.detect(self.lm, t)
                rows.append({"group": gname, "sample": f"{gname}_{i:03d}",
                             "is_watermarked": int(gname == "watermarked"), **r})
        save_csv(rows, self.P["results"] / "E3_watermark_base.csv")
        z = np.array([r["z"] for r in rows])
        y = np.array([r["is_watermarked"] for r in rows])
        base = {"auroc_z": roc_auc(y, z),
                "tpr_at_z4": float(np.mean(z[y == 1] > 4.0)),
                "fpr_at_z4": float(np.mean(z[y == 0] > 4.0)),
                "mean_z_watermarked": float(z[y == 1].mean()),
                "mean_z_nonwatermarked": float(z[y == 0].mean())}

        atk_rows = []
        for attack in ATTACKS:
            key = attack_key(attack)
            rounds = int(attack[-1]) if attack.startswith("A5") else 0
            for i, t in enumerate(self.wm_tok):
                seed = int(text_hash(f"wm|{attack}|{i}")[:12], 16)
                x = apply_attack(key, t, self.lm, seed=seed, rounds=rounds, strength=0.45)
                r = self.wm.detect(self.lm, x)
                atk_rows.append({"attack": attack, "sample": f"wm_{i:03d}",
                                 "orig_len": len(t), "new_len": len(x),
                                 **fidelity(t, x), **r})
            self.log(f"  水印 × {attack} 完成")
        save_csv(atk_rows, self.P["results"] / "E3_watermark_attacks.csv")

        atk_summary = []
        for attack in ATTACKS:
            rr = [r for r in atk_rows if r["attack"] == attack]
            atk_summary.append({
                "attack": attack, "attack_label": ATTACK_LABELS[attack],
                "mean_z": round(float(np.mean([r["z"] for r in rr])), 3),
                "detection_rate_at_z4": round(float(np.mean([r["decision"] for r in rr])), 4),
                "mean_green_rate": round(float(np.mean([r["green_rate"] for r in rr])), 4),
                "jaccard": round(float(np.mean([r["jaccard"] for r in rr])), 4),
                "trigram_recall": round(float(np.mean([r["trigram_recall"] for r in rr])), 4),
            })
        spoof_rows = []
        for strength in [0.0, 0.15, 0.30, 0.45, 0.60]:
            for i, t in enumerate(self.human):
                x = self.spoof(t, strength) if strength > 0 else t
                r = self.wm.detect(self.lm, x)
                spoof_rows.append({"strength": strength, "sample": f"human_{i:03d}",
                                   **fidelity(t, x), **r})
        save_csv(spoof_rows, self.P["results"] / "E3_spoofing.csv")
        spoof_summary = [{
            "strength": s,
            "fpr_at_z4": round(float(np.mean([r["decision"] for r in spoof_rows
                                              if r["strength"] == s])), 4),
            "mean_z": round(float(np.mean([r["z"] for r in spoof_rows
                                           if r["strength"] == s])), 3),
            "jaccard": round(float(np.mean([r["jaccard"] for r in spoof_rows
                                           if r["strength"] == s])), 4),
        } for s in [0.0, 0.15, 0.30, 0.45, 0.60]]
        save_json({"baseline": base, "attack_summary": atk_summary,
                   "spoofing_summary": spoof_summary,
                   "note": "z_threshold=4.0；水印为 KGW 软红名单，非商用 SynthID"},
                  self.P["results"] / "E3_summary.json")
        self.log(f"E3 完成：基线 AUROC={base['auroc_z']:.3f}，z>4 命中率={base['tpr_at_z4']:.3f}")
        return self

    # ---------------- E4 ----------------
    def e4(self):
        self.log("E4 误报偏见分层 ...")
        # 分层变量用「词汇多样性」而非困惑度，避免与检测器分数循环论证
        div = [len(set(t)) / max(1, len(t)) for t in self.human]
        med = float(np.median(div))
        rows = []
        for i, t in enumerate(self.human):
            sc = self.scores(t)
            row = {"sample": f"human_{i:03d}", "lexical_diversity": round(div[i], 4),
                   "stratum": "低复杂度(类受限表达)" if div[i] <= med else "高复杂度"}
            for d in DETECTOR_NAMES:
                v = sc[d]
                row[d] = -v if self.calib[d]["flip"] else v
                row[f"flag_{d}"] = int(row[d] > self.calib[d]["thr_5pct"])
            rows.append(row)
        save_csv(rows, self.P["results"] / "E4_bias.csv")
        summary = {}
        for stratum in ["低复杂度(类受限表达)", "高复杂度"]:
            rr = [r for r in rows if r["stratum"] == stratum]
            summary[stratum] = {"n": len(rr),
                                "mean_diversity": round(float(np.mean([r["lexical_diversity"] for r in rr])), 4),
                                **{d: round(float(np.mean([r[f"flag_{d}"] for r in rr])), 4)
                                   for d in DETECTOR_NAMES}}
        save_json({"split_median_diversity": med, "strata": summary,
                   "note": "分层变量为词汇多样性(type/token)，阈值沿用 E1 的 5%FPR 校准；"
                           "中文演示样本仅作定性对照，不纳入统计推断"},
                  self.P["results"] / "E4_summary.json")
        self.log("E4 完成")
        return self

    def run(self):
        self.build().e1().e2().e3().e4()
        self.log("全部实验完成，原始数据已写入 results/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    Experiment(quick=a.quick).run()


if __name__ == "__main__":
    main()
