"""根据 results/ 下的真实实验数据生成对比图表与汇总 HTML 页。

运行： python -m src.make_charts
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .utils import paths

P = paths()
FIG = P["figures"]
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
plt.rcParams["savefig.bbox"] = "tight"

C_AI = "#c0392b"
C_HUMAN = "#2471a3"
C_WM = "#8e44ad"
C_ACC = "#d35400"
GRID = dict(alpha=0.3, linestyle="--", linewidth=0.6)

DET_CN = {
    "gltr_top10": "GLTR Top-10", "logrank": "Log-Rank",
    "perplexity": "Perplexity(−PPL)", "burstiness": "Burstiness",
    "detectgpt": "DetectGPT", "fast_detectgpt": "Fast-DetectGPT",
    "binoculars": "Binoculars", "supervised": "Supervised",
}
ORDER = list(DET_CN)


def _load():
    e1 = P["results"] / "E1_metrics.json"
    e2 = P["results"] / "E2_summary.json"
    e2c = P["results"] / "E2_summary.csv"
    e3 = P["results"] / "E3_summary.json"
    e4 = P["results"] / "E4_summary.json"
    return (json.load(open(e1, encoding="utf-8")),
            json.load(open(e2, encoding="utf-8")),
            pd.read_csv(e2c, encoding="utf-8-sig"),
            json.load(open(e3, encoding="utf-8")),
            json.load(open(e4, encoding="utf-8")))


def fig1(e1):
    m = e1["metrics"]
    dets = ORDER
    auc = [m[d]["auroc"] for d in dets]
    lo = [m[d]["auroc_ci95"][0] for d in dets]
    hi = [m[d]["auroc_ci95"][1] for d in dets]
    t1 = [m[d]["tpr_at_1pct_fpr"] for d in dets]
    x = np.arange(len(dets))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    ax[0].bar(x, auc, color=C_AI, alpha=0.85,
              yerr=[np.array(auc) - np.array(lo), np.array(hi) - np.array(auc)],
              capsize=3, ecolor="#333")
    ax[0].axhline(0.5, color="#666", ls="--", lw=1)
    ax[0].set_ylim(0, 1.08); ax[0].set_ylabel("AUROC")
    ax[0].set_title("E1 基线检测能力（含 bootstrap 95% CI）")
    ax[1].bar(x - 0.2, t1, 0.4, label="TPR@1%FPR", color=C_ACC)
    ax[1].bar(x + 0.2, [m[d]["tpr_at_5pct_fpr"] for d in dets], 0.4,
              label="TPR@5%FPR", color=C_HUMAN)
    ax[1].set_ylim(0, 1.08); ax[1].set_ylabel("真阳性率")
    ax[1].set_title("固定误报率下的召回")
    ax[1].legend(fontsize=9)
    for a in ax:
        a.set_xticks(x); a.set_xticklabels([DET_CN[d] for d in dets], rotation=35, ha="right", fontsize=9)
        a.grid(axis="y", **GRID)
    fig.tight_layout(); fig.savefig(FIG / "fig1_baseline.png"); plt.close(fig)


def fig2(df):
    piv = df.pivot(index="attack", columns="detector", values="tpr_at_fixed_5pct_thr")
    atk_order = json.load(open(P["results"] / "E2_summary.json", encoding="utf-8"))["attacks"]
    piv = piv.reindex(atk_order)[ORDER]
    labels = json.load(open(P["results"] / "E2_summary.json", encoding="utf-8"))["attack_labels"]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    im = ax.imshow(piv.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([DET_CN[d] for d in ORDER], rotation=35, ha="right")
    ax.set_yticks(range(len(atk_order))); ax.set_yticklabels([labels[a] for a in atk_order])
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if 0.25 < v < 0.8 else "#222")
    ax.set_title("E2 规避手段 × 检测器：TPR@固定 5%FPR 阈值\n（阈值在原始人类文本上校准，攻击后不重校准；绿色=仍能抓住，红色=被绕过）")
    fig.colorbar(im, ax=ax, shrink=0.85, label="TPR")
    fig.tight_layout(); fig.savefig(FIG / "fig2_attack_heatmap.png"); plt.close(fig)


def fig3(df):
    seq = ["A0_original", "A5_recursive_r1", "A5_recursive_r2",
           "A5_recursive_r3", "A5_recursive_r5"]
    fig, ax = plt.subplots(figsize=(9.5, 5))
    for d in ["gltr_top10", "detectgpt", "fast_detectgpt", "perplexity", "supervised"]:
        v = [float(df[(df.attack == a) & (df.detector == d)]["tpr_at_fixed_5pct_thr"].iloc[0])
             for a in seq]
        ax.plot(range(len(seq)), v, marker="o", label=DET_CN[d], lw=2)
    ax.set_xticks(range(len(seq))); ax.set_xticklabels(["原始", "1 轮", "2 轮", "3 轮", "5 轮"])
    ax.set_xlabel("递归改写轮数"); ax.set_ylabel("TPR@固定 5%FPR 阈值")
    ax.set_ylim(-0.05, 1.05); ax.grid(**GRID)
    ax.set_title("E2 递归改写轮数 vs 检测召回")
    ax.legend(fontsize=9, ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "fig3_recursive.png"); plt.close(fig)


def fig4(e3):
    a = e3["attack_summary"]
    labels = [r["attack_label"] for r in a]
    z = [r["mean_z"] for r in a]
    det = [r["detection_rate_at_z4"] for r in a]
    x = np.arange(len(a))
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5))
    ax[0].bar(x, z, color=C_WM, alpha=0.9)
    ax[0].axhline(4.0, color=C_AI, ls="--", label="判定阈值 z=4")
    ax[0].set_ylabel("平均 z 统计量"); ax[0].set_title("E3 各规避手段下的水印 z 值")
    ax[0].legend()
    ax[1].bar(x, det, color=C_AI, alpha=0.85)
    ax[1].set_ylim(0, 1.08); ax[1].set_ylabel("检出率（z>4）")
    ax[1].set_title("E3 水印检出率衰减")
    for a_ in ax:
        a_.set_xticks(x); a_.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
        a_.grid(axis="y", **GRID)
    fig.tight_layout(); fig.savefig(FIG / "fig4_watermark.png"); plt.close(fig)


def fig5(e3):
    s = e3["spoofing_summary"]
    x = [r["strength"] for r in s]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax[0].plot(x, [r["fpr_at_z4"] for r in s], marker="o", color=C_AI, lw=2.2, label="人类文本误判率")
    ax[0].axhline(0.05, color="#666", ls="--", label="可接受误报 5%")
    ax[0].set_ylim(-0.05, 1.08); ax[0].set_xlabel("水印伪造强度（被替换词比例）")
    ax[0].set_ylabel("FPR@z>4"); ax[0].set_title("E3 伪造水印：把人类文本「染绿」")
    ax[0].legend(fontsize=9); ax[0].grid(**GRID)
    ax[1].plot([r["jaccard"] for r in s], [r["fpr_at_z4"] for r in s],
               marker="s", color=C_ACC, lw=2)
    ax[1].set_xlabel("词集合 Jaccard（保真度代理）"); ax[1].set_ylabel("误判率")
    ax[1].set_title("伪造代价：改动不大即可造成误报")
    ax[1].grid(**GRID)
    fig.tight_layout(); fig.savefig(FIG / "fig5_spoofing.png"); plt.close(fig)


def fig6(df):
    one = df[df.detector == "gltr_top10"].copy()
    fig, ax = plt.subplots(figsize=(9, 5.6))
    sc = ax.scatter(one["jaccard"], 1 - one["tpr_at_fixed_5pct_thr"],
                    s=90, c=one["trigram_recall"], cmap="viridis", edgecolor="#333", zorder=3)
    for _, r in one.iterrows():
        ax.annotate(r["attack_label"], (r["jaccard"], 1 - r["tpr_at_fixed_5pct_thr"]),
                    fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("词集合 Jaccard（保真度代理，越高=改动越小）")
    ax.set_ylabel("绕过成功率（1 − TPR）")
    ax.set_title("E2 绕过有效性与文本改动代价的权衡（GLTR Top-10）")
    ax.grid(**GRID); fig.colorbar(sc, ax=ax, label="3-gram 保留率")
    fig.tight_layout(); fig.savefig(FIG / "fig6_tradeoff.png"); plt.close(fig)


def fig7(e4):
    st = e4["strata"]
    keys = list(st.keys())
    dets = ORDER
    x = np.arange(len(dets)); w = 0.36
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for i, k in enumerate(keys):
        ax.bar(x + (i - 0.5) * w, [st[k][d] for d in dets], w, label=k)
    ax.set_xticks(x); ax.set_xticklabels([DET_CN[d] for d in dets], rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("误报率（同样 5%FPR 校准阈值下）")
    ax.set_title("E4 人类文本按词汇复杂度分层后的误报差异")
    ax.legend(); ax.grid(axis="y", **GRID)
    fig.tight_layout(); fig.savefig(FIG / "fig7_bias.png"); plt.close(fig)


def fig8():
    p = P["results"] / "E2_attack_scores.csv"
    df = pd.read_csv(p, encoding="utf-8-sig")
    combos = [("A0_original", "原始"), ("A1_lexical", "词汇重采样"),
              ("A5_recursive_r5", "递归改写 5 轮")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, d in zip(axes, ["gltr_top10", "detectgpt"]):
        data = []
        for a, _ in combos:
            v = df[(df.attack == a) & (df.detector == d) & (df.label == 1)]["score"]
            data.append(v.values)
        h = df[(df.attack == "A0_original") & (df.detector == d) & (df.label == 0)]["score"]
        parts = [h.values] + data
        ax.violinplot(parts, showmedians=True, widths=0.8)
        ax.set_xticks(range(1, len(parts) + 1))
        ax.set_xticklabels(["人类"] + [c[1] for c in combos], fontsize=8.5)
        ax.set_title(f"{DET_CN[d]} 分数分布")
        ax.grid(axis="y", **GRID)
    fig.suptitle("E2 改写前后机器文本分数向人类分布漂移")
    fig.tight_layout(); fig.savefig(FIG / "fig8_distributions.png"); plt.close(fig)


def fig9():
    p = P["results"] / "E5_decoding_summary.json"
    data = json.load(open(p, encoding="utf-8"))
    dets = ["gltr_top10", "perplexity", "detectgpt", "fast_detectgpt", "supervised"]
    names = [c["name"] for c in data["configs"]]
    x = np.arange(len(names)); w = 0.16
    fig, ax = plt.subplots(figsize=(12.5, 5))
    for i, d in enumerate(dets):
        v = [next(r["tpr_at_fixed_5pct_thr"] for r in data["summary"]
                  if r["config"] == n and r["detector"] == d) for n in names]
        ax.bar(x + (i - 2) * w, v, w, label=DET_CN[d])
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("TPR@E1 固定 5%FPR 阈值"); ax.set_ylim(0, 1.08)
    ax.set_title("E5 换解码配置（代理'不同模型'）后，检测器召回的漂移\n阈值与方向均沿用 E1，不重校准")
    ax.text(len(names) - 1, 0.06, "全部 0.000\n(AUROC 反转)", ha="center", fontsize=9,
            color="#c0392b", fontweight="bold")
    ax.legend(fontsize=9, ncol=3); ax.grid(axis="y", **GRID)
    fig.tight_layout(); fig.savefig(FIG / "fig9_decoding.png"); plt.close(fig)


def fig10():
    """个人文章输入通道：自己的文章经改写后对各检测器的影响 + 水印双向失效。"""
    d = P["results"] / "user_lab"
    s = pd.read_csv(d / "E2_summary.csv", encoding="utf-8-sig")
    e3 = json.load(open(d / "E3_summary.json", encoding="utf-8"))
    attacks = list(dict.fromkeys(s["attack"]))
    labels = [ATTACK_CN.get(a, a) for a in attacks]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) 用户文章误报率热力图
    ax = axes[0][0]
    mat = np.array([[float(s[(s.attack == a) & (s.detector == dd)]["fpr_human_same_attack"].iloc[0])
                     for dd in ORDER] for a in attacks])
    im = ax.imshow(mat, cmap="Reds", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([DET_CN[x] for x in ORDER],
                                                        rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(attacks))); ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(attacks)):
        for j in range(len(ORDER)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if mat[i, j] > 0.6 else "#374151")
    ax.set_title("(a) 自己的文章经改写后的误报率（固定 5%FPR 阈值，不重校准）", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046)

    # (b) 递归轮次 → 误报反噬
    ax = axes[0][1]
    seq = ["A0_original", "A5_recursive_r1", "A5_recursive_r2", "A5_recursive_r3", "A5_recursive_r5"]
    for dd in ["gltr_top10", "perplexity", "fast_detectgpt", "supervised"]:
        v = [float(s[(s.attack == a) & (s.detector == dd)]["fpr_human_same_attack"].iloc[0]) for a in seq]
        ax.plot(range(len(seq)), v, "o-", label=DET_CN[dd], linewidth=1.8, markersize=5)
    ax.set_xticks(range(len(seq))); ax.set_xticklabels(["原始", "1 轮", "2 轮", "3 轮", "5 轮"])
    ax.set_ylabel("用户文章误报率"); ax.set_ylim(-0.05, 1.05)
    ax.set_title("(b) 越改越像机器：递归改写的误报反噬", fontsize=11)
    ax.legend(fontsize=8); ax.grid(**GRID)

    # (c) 水印 z 衰减
    ax = axes[1][0]
    z = [r["mean_z"] for r in e3["attack_summary"]]
    ax.bar(range(len(z)), z, color=[C_WM if x > 4 else "#aab7c4" for x in z])
    ax.axhline(4.0, color=C_ACC, linestyle="--", linewidth=1.2, label="z=4 判定线")
    ax.set_xticks(range(len(z)))
    ax.set_xticklabels([ATTACK_CN.get(r["attack"], r["attack"]) for r in e3["attack_summary"]],
                       rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("平均 z"); ax.set_title("(c) 水印被改写擦除：递归 5 轮后 z 跌破判定线", fontsize=11)
    ax.legend(fontsize=8); ax.grid(axis="y", **GRID)

    # (d) 水印栽赃
    ax = axes[1][1]
    sp = e3["spoofing_summary"]
    ax.plot([r["strength"] for r in sp], [r["fpr_at_z4"] for r in sp],
            "o-", color=C_AI, linewidth=2, label="用户文章被判带水印")
    ax.plot([r["strength"] for r in sp], [r["jaccard"] for r in sp],
            "s--", color=C_HUMAN, linewidth=1.6, label="字集合 Jaccard（改动不大）")
    ax.set_xlabel("染绿强度"); ax.set_ylim(-0.05, 1.05); ax.grid(**GRID)
    ax.set_title("(d) 水印也可被栽赃：改动不大却能被判带水印", fontsize=11)
    ax.legend(fontsize=8)

    fig.suptitle("个人文章通道（中文，字级 token）：改写对抗检测的代价与水印双向失效", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG / "fig10_user_lab.png"); plt.close(fig)


ATTACK_CN = {
    "A0_original": "原始", "A1_lexical": "词汇重采样", "A2_syntax": "语序改写",
    "A3_surface": "表面扰动", "A4_burstiness": "突发性注入",
    "A5_recursive_r1": "递归1轮", "A5_recursive_r2": "递归2轮",
    "A5_recursive_r3": "递归3轮", "A5_recursive_r5": "递归5轮",
    "A6_style_prompt": "风格提示",
}


def make_html():
    items = [
        ("fig1_baseline.png", "E1 基线：白盒上界设定下各检测器几乎满分，burstiness 明显偏弱"),
        ("fig2_attack_heatmap.png", "E2 核心对照：10 种规避手段 × 8 个检测器的召回热力图"),
        ("fig3_recursive.png", "E2 递归改写的单调削弱效应"),
        ("fig4_watermark.png", "E3 水印 z 值与检出率衰减"),
        ("fig5_spoofing.png", "E3 伪造水印导致人类文本误报"),
        ("fig6_tradeoff.png", "E2 绕过有效性与文本改动代价"),
        ("fig7_bias.png", "E4 人类文本复杂度分层的误报差异"),
        ("fig8_distributions.png", "E2 分数分布漂移"),
        ("fig9_decoding.png", "E5 换解码配置后的检测器召回漂移"),
        ("fig10_user_lab.png", "个人文章通道：改写对抗检测的误报反噬与水印双向失效"),
    ]
    cards = "\n".join(
        f'<section><h2>{i}. {title}</h2><img src="{fn}" alt="{title}"></section>'
        for i, (fn, title) in enumerate(items, 1))
    html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>文本 AI 检测 / 去 AI 特征攻防实验 · 对比图表</title>
<style>body{{font-family:"Microsoft YaHei",system-ui,sans-serif;max-width:1080px;margin:0 auto;
padding:32px;background:#f7f8fa;color:#1f2937}}h1{{font-size:26px}}header{{border-bottom:2px solid #c0392b;padding-bottom:14px}}
section{{background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:18px;margin:22px 0;
box-shadow:0 1px 3px rgba(0,0,0,.05)}}h2{{font-size:16px;color:#374151}}img{{width:100%;height:auto}}
.note{{background:#fff7ed;border-left:4px solid #d35400;padding:12px 16px;font-size:14px;line-height:1.7}}
</style></head><body><header><h1>文本 AI 检测 / 去 AI 特征攻防实验 · 对比图表</h1>
<p>全部图表由 <code>src/make_charts.py</code> 依据 <code>results/</code> 下真实实验数据生成，可一键复现。</p></header>
<div class="note"><b>解读边界：</b>本实验以词级 n-gram 代理语言模型同时承担「生成」与「评分」，
属于对检测器最有利的白盒上界设定；绝对数值不可外推到商用大模型。图表仅用于呈现
「统计指纹 vs 改写攻击」的交互机制。</div>
{cards}</body></html>"""
    (FIG / "index.html").write_text(html, encoding="utf-8")


def main():
    e1, e2, df, e3, e4 = _load()
    for fn in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10]:
        try:
            fn(e1) if fn is fig1 else \
            fn(df) if fn in (fig2, fig3, fig6) else \
            fn(e3) if fn in (fig4, fig5) else \
            fn(e4) if fn is fig7 else fn()
            print("OK", fn.__name__)
        except Exception as e:
            print("FAIL", fn.__name__, type(e).__name__, str(e)[:160])
    make_html()
    print("图表输出：", FIG)


if __name__ == "__main__":
    main()
