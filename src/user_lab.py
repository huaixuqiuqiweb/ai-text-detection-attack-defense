# -*- coding: utf-8 -*-
"""个人文章输入通道：把任意一篇自己的文章接进原有 E1–E4 攻防协议。

用法：
    python -m src.user_lab                                  # 用内置演示中文文章
    python -m src.user_lab --input 我的文章.txt --title "…"  # 换成自己的文章
    python -m src.user_lab --input essay.txt --out-dir results/user_lab_mine

设计要点（详见 docs/07_个人文章对抗检测实验.md）：
1) 不改主实验：原 results/ 根目录的 E1–E5 数据与结论保持字节级不变；
   本通道把同协议输出写到独立目录（默认 results/user_lab/）。
2) 中英文适配：中文按「单字 + ASCII 词 + 统一标点」做 token 化，
   插入词表从该文章自身的词表内挑选，避免 OOV 伪影污染检测分数。
3) 训练/测试隔离：文章切成等长块，前 70% 训练代理 LM，后 30% 作为待检测文本；
   机器文本由同一代理 LM 采样生成（白盒上界）。
4) 只报告「相对分数变化 / 是否跨过固定阈值 / 保真度」，不输出 AI 概率、
   不判定作者，不提供任何面向真实商用检测器的规避保证。
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from .attacks import ATTACK_LABELS, set_lexicon
from .detectors import DetectorSuite
from .language_model import NGramLM, UNK, BOS
from .metrics import calibrate_direction, threshold_at_fpr
from .run_experiment import ATTACKS, Experiment
from .utils import paths, save_csv, save_json, set_seed, text_hash, tokenize
from .watermark import KGWatermark

ROOT = paths()["root"]
DEFAULT_INPUT = ROOT / "data" / "user_article_demo.txt"
DEFAULT_OUT = ROOT / "results" / "user_lab"

CN_PUNCT_MAP = {
    "，": ",", "。": ".", "！": "!", "？": "?", "；": ";", "：": ":",
    "（": "(", "）": ")", "「": "\"", "」": "\"", "『": "\"", "』": "\"",
    "【": "(", "】": ")", "、": ",", "—": "-", "…": ".",
    "“": "\"", "”": "\"", "‘": "'", "’": "'", "《": "\"", "》": "\"",
}
LAB_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[\u4e00-\u9fff]|[.,;:!?()\"'\-—]", re.I)
LAB_PUNCT = {".", "!", "?", ",", ";", ":", "\"", "'", "-", "—", "(", ")"}


def tokenize_lab(text: str, lang: str) -> list[str]:
    if lang == "en":
        return tokenize(text)
    t = text.translate(str.maketrans(CN_PUNCT_MAP))
    return [x.lower() for x in LAB_TOKEN_RE.findall(t)]


def detect_lang(text: str) -> str:
    n = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    return "zh" if n / max(1, len(text)) > 0.15 else "en"


def zh_lexicon(lm: NGramLM) -> dict:
    """从文章自身词表内挑单字，保证插入 token 不引入 OOV 伪影。"""
    zh = [w for w in lm.id2w if w not in (UNK, BOS) and w not in LAB_PUNCT
          and len(w) == 1 and "\u4e00" <= w <= "\u9fff"]
    pool = zh[:12] or [w for w in lm.id2w if w not in (UNK, BOS) and w not in LAB_PUNCT][:12]
    return {"discourse": pool[:4] or pool, "colloquial": pool[4:8] or pool,
            "connectors": pool[8:12] or pool}


class UserLab(Experiment):
    """复用 Experiment 的 e1/e2/e3/e4，仅替换 build() 的语料来源。"""

    def __init__(self, input_path: Path, out_dir: Path, block: int = 80,
                 quick: bool = False, title: str = "（未命名）"):
        super().__init__(quick=quick)
        self.input_path = Path(input_path)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.P["results"] = self.out_dir
        self.block = block
        self.title = title
        self.lang = "zh"
        self.meta: dict = {}

    def build(self):
        set_seed()
        text = self.input_path.read_text(encoding="utf-8")
        self.lang = detect_lang(text)
        toks = tokenize_lab(text, self.lang)
        self.log(f"输入 {self.input_path.name}｜语言 {self.lang}｜字符 {len(text)}｜token {len(toks)}")

        block = self.block
        while len(toks) // block < 10 and block >= 20:
            block //= 2
        self.block = block
        blocks = [toks[i:i + block] for i in range(0, len(toks), block)]
        blocks = [b for b in blocks if len(b) >= block * 0.8]
        n = len(blocks)
        if n < 10:
            raise ValueError(f"文章过短：仅切出 {n} 个块（每块 {block} token），至少需要 10 块；"
                             "请提供更长的文本或减小 --block。")
        split = int(n * 0.70)
        if n - split < 6:
            split = int(n * 0.60)
        train_blocks, test_blocks = blocks[:split], blocks[split:]
        self.log(f"切块 {n} 个（每块 {block} token）｜训练 {len(train_blocks)}、测试 {len(test_blocks)}（严格隔离）")

        vsize = 2000 if self.lang == "zh" else 6000
        self.lm = NGramLM(vocab_size=vsize, order=3).fit(train_blocks)
        self.lm_aux = NGramLM(vocab_size=vsize, order=2).fit(train_blocks)
        assert self.lm.id2w == self.lm_aux.id2w, "双模型词表必须一致"
        self.wm = KGWatermark(self.lm.V, gamma=0.5, delta=2.0)
        self.suite = DetectorSuite(self.lm, self.lm_aux, n_perturb=self.n_perturb)
        self.log(f"代理 LM 词表 {self.lm.V}，4-gram 上下文 {len(self.lm.counts[4])}")

        if self.lang == "zh":
            set_lexicon(**zh_lexicon(self.lm))
            self.log("已切换为文章内词表的插入词表（避免 OOV 伪影）")

        prefixes = [b[:8] for b in train_blocks if len(b) > 10]
        if not prefixes:
            raise ValueError("训练块过短，无法构造生成前缀")
        rng = np.random.default_rng(20261229)
        topk = min(40, self.lm.V - 1)

        def gen(i, watermark=None, tag=""):
            p = prefixes[(i * 7 + 3) % len(prefixes)]
            return self.lm.generate(p, self.block, 0.9, topk,
                                    rng=np.random.default_rng(int(text_hash(f"{tag}|{i}")[:12], 16)),
                                    watermark=watermark)[0]

        n_train = min(6, max(2, len(test_blocks) // 3))
        tr_h = test_blocks[:n_train]
        tr_a = [gen(i, tag="supervised") for i in range(n_train)]
        self.suite.fit_supervised([(t, 0) for t in tr_h] + [(t, 1) for t in tr_a])
        self.log(f"监督检测器已训练（{2 * n_train} 条，与测试集隔离）")

        self.human = test_blocks[n_train:]
        self.H = len(self.human)
        self.A = self.H
        self.ai = [gen(i, tag="ai") for i in range(self.A)]
        self.wm_tok = [gen(i, watermark=self.wm, tag="wm") for i in range(self.A)]
        self.log(f"测试集：用户文章 {self.H}，机器 {self.A}，水印 {len(self.wm_tok)}")

        self.meta = {
            "title": self.title, "input_file": self.input_path.relative_to(ROOT).as_posix(),
            "language": self.lang, "n_chars": len(text), "n_tokens": len(toks),
            "block_size": self.block, "n_blocks": n,
            "n_train_blocks": len(train_blocks), "n_test_blocks": len(test_blocks),
            "n_eval_user": self.H, "vocab_size": self.lm.V, "seed": 20261229,
            "representation": "中文：单字 + ASCII 词 + 统一标点；英文：小写词级" if self.lang == "zh"
                              else "小写词级 token 序列",
            "protocol": "复用 Experiment.e1/e2/e3/e4；阈值在原始人类样本上校准，攻击后不重校准",
            "boundary": "白盒代理设定；只报告相对分数变化与固定阈值跨越情况，"
                        "不输出 AI 概率、不判定作者、不保证对真实商用检测器有效",
        }
        save_json(self.meta, self.out_dir / "U0_meta.json")
        return self

    def extras(self):
        """生成「用户文章视角」的汇总与自动报告。"""
        p = self.out_dir / "E2_summary.csv"
        if not p.exists():
            return self
        import csv
        rows = list(csv.DictReader(p.open(encoding="utf-8-sig")))
        base = {r["detector"]: r for r in rows if r["attack"] == "A0_original"}
        # 从长表算「分数漂移」：不跨阈值时，分数也可能被明显推动
        long = list(csv.DictReader((self.out_dir / "E2_attack_scores.csv").open(encoding="utf-8-sig")))
        acc = {}
        for r in long:
            k = (r["attack"], r["detector"], r["label"])
            acc.setdefault(k, []).append(float(r["score"]))
        mean = lambda k: float(np.mean(acc.get(k, [0.0])))
        view = []
        for r in rows:
            d = r["detector"]
            b = base[d]
            a = r["attack"]
            view.append({
                "attack": a, "attack_label": r["attack_label"], "detector": d,
                "user_fpr_original": b["fpr_human_same_attack"],
                "user_fpr_after_attack": r["fpr_human_same_attack"],
                "ai_tpr_original": b["tpr_at_fixed_5pct_thr"],
                "ai_tpr_after_attack": r["tpr_at_fixed_5pct_thr"],
                "evasion_success": r["detection_drop_vs_original"],
                "false_positive_backfire": round(float(r["fpr_human_same_attack"])
                                                 - float(b["fpr_human_same_attack"]), 4),
                "delta_ai_score": round(mean((a, d, "1")) - mean(("A0_original", d, "1")), 4),
                "delta_user_score": round(mean((a, d, "0")) - mean(("A0_original", d, "0")), 4),
                "jaccard": r["jaccard"], "trigram_recall": r["trigram_recall"],
            })
        save_csv(view, self.out_dir / "U2_user_view.csv")

        e1 = json.loads((self.out_dir / "E1_metrics.json").read_text(encoding="utf-8"))
        e3 = json.loads((self.out_dir / "E3_summary.json").read_text(encoding="utf-8"))
        best = sorted([v for v in view if v["attack"] != "A0_original"],
                      key=lambda v: -float(v["evasion_success"]))[:6]
        lines = [
            f"# 个人文章对抗检测 · 自动报告（{self.title}）", "",
            "> 本报告只描述**在白盒代理设定下、固定阈值的相对变化**，不输出 AI 概率、"
            "不判定文章作者、不保证对任何真实商用检测器有效。见 `docs/07`。", "",
            "## 1. 输入与设定", "",
            f"- 输入：`{self.meta['input_file']}`｜语言 {self.lang}｜字符 {self.meta['n_chars']}｜token {self.meta['n_tokens']}",
            f"- 切块 {self.meta['n_blocks']} 个（每块 {self.block} token），训练/测试严格隔离，词表 {self.lm.V}",
            f"- 评估：用户文章 {self.H} 段 vs 同长度机器文本 {self.A} 段；8 个检测器 + KGW 水印 z 检验",
            "- 阈值在本通道原始人类样本上按 5% FPR 校准，**所有攻击后不重校准**（与主实验 E2 同协议）", "",
            "## 2. 基线", "",
            "| 检测器 | AUROC | TPR@5%FPR |", "|---|---|---|",
        ]
        for d, v in e1["metrics"].items():
            lines.append(f"| {d} | {v['auroc']:.3f} | {v['tpr_at_5pct_fpr']:.3f} |")
        lines += ["", "## 3. 规避效果（按绕过成功率排序，前 6 组）", "",
                  "| 攻击 | 检测器 | 机器召回下降 | 用户文章误报上升 | Jaccard |",
                  "|---|---|---|---|---|"]
        for v in best:
            lines.append(f"| {v['attack_label']} | {v['detector']} | "
                         f"{float(v['evasion_success']):+.3f} | "
                         f"{float(v['false_positive_backfire']):+.3f} | {v['jaccard']} |")
        drift = sorted(view, key=lambda v: abs(float(v["delta_ai_score"])), reverse=True)[:6]
        lines += ["", "### 分数漂移（不跨阈值也可能被推动）", "",
                  "| 攻击 | 检测器 | 机器文本 Δ | 用户文章 Δ |",
                  "|---|---|---|---|"]
        for v in drift:
            lines.append(f"| {v['attack_label']} | {v['detector']} | "
                         f"{float(v['delta_ai_score']):+.3f} | {float(v['delta_user_score']):+.3f} |")
        lines += ["", "## 4. 水印", "",
                  f"- 基线 AUROC(z)={e3['baseline']['auroc_z']:.3f}，"
                  f"z>4 命中率={e3['baseline']['tpr_at_z4']:.3f}",
                  "- 攻击后 z 与检出率：", ""]
        for r in e3["attack_summary"]:
            lines.append(f"  - {r['attack_label']}：z={r['mean_z']:.2f}，"
                         f"检出率={r['detection_rate_at_z4']:.3f}，Jaccard={r['jaccard']}")
        lines += ["", "- 对用户文章「染绿」伪造水印：", ""]
        for r in e3["spoofing_summary"]:
            lines.append(f"  - 强度 {r['strength']}：误判率={r['fpr_at_z4']:.3f}，"
                         f"z={r['mean_z']:.2f}，Jaccard={r['jaccard']}")
        lines += ["", "## 5. 边界与伦理", "",
                  "- 代理 LM 是词/字级插值 4-gram，不是 Transformer 大模型；生成与评分共用同一模型，",
                  "  属对检测器最有利的白盒上界，绝对数值不可外推。",
                  "- 规避手段为规则化 token 级近似，未实现优化式自适应攻击，可能低估攻击方能力；",
                  "  中文以单字为 token，Jaccard 等保真度指标与词级设定不可直接比较。",
                  "- 本通道用于**自己的文章**做对照实验；不得用于判定他人文本或作为学术诚信证据。",
                  "- 检测分数与水印结果只作复核线索，教师端判定见 `docs/03` 第 4 节与 `docs/06`。", ""]
        (self.out_dir / "U4_report.md").write_text("\n".join(lines), encoding="utf-8")
        self.log(f"已生成 U0_meta.json / U2_user_view.csv / U4_report.md")
        return self


def main():
    ap = argparse.ArgumentParser(description="个人文章对抗检测对照实验通道")
    ap.add_argument("--input", default=str(DEFAULT_INPUT), help="自己的文章（UTF-8 文本）")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT), help="输出目录（与主实验隔离）")
    ap.add_argument("--block", type=int, default=80, help="切块长度（token 数，过短时自动减半）")
    ap.add_argument("--title", default="内置演示文章（构造文本）")
    ap.add_argument("--quick", action="store_true", help="缩减扰动与 bootstrap 次数")
    a = ap.parse_args()
    t0 = time.time()
    lab = UserLab(Path(a.input), Path(a.out_dir), block=a.block, quick=a.quick, title=a.title)
    (lab.build().e1().e2().e3().e4().extras())
    print(f"完成，用时 {time.time() - t0:.1f}s；输出目录 {a.out_dir}")


if __name__ == "__main__":
    main()
