# -*- coding: utf-8 -*-
"""
多模态研判流程原型 —— 流程合规检查器，不是检测器。

输入：证据清单 JSON（模态 / 独立性 / 矛盾 / 可核验性 / 采集状态）
输出：流程状态 + 书面理由 + 护栏提示（不输出 AI 概率，不自动作出处分）

设计依据见 docs/06_多模态研判流程设计.md 第 3 节「融合架构：
证据链一致性 + 反证优先（不做加权打分）」。

用法：
    python -m src.multimodal_review --demo
    python -m src.multimodal_review --case data/review_cases.json --out results/multimodal_review_demo.md
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# 状态：只描述"流程走到哪一步"，不描述"是不是 AI 写的"
STATES = {
    "S0": "正常归档（不认定、不记录疑点）",
    "S1": "非惩罚性复核（补采证据），不作认定",
    "S2": "撤销疑点（反证优先 / 证据矛盾 / 无法认定）",
    "S3": "进入正式学术诚信流程（须给予陈述与申诉机会，不自动处分）",
    "S4": "需核验溯源链（水印/审计阳性但密钥链或账号链存疑）",
}

# 反例护栏：全部来自本项目 results/ 实测，用于提醒研判人
GUARDS = {
    "M1": "M1 相关误差不独立：8 个检测器共用评分内核，合起来仍只算一个模态；"
          "E2 显示 supervised 召回恒 1.0 时人类文本 FPR 可达 0.925，E5 显示换解码配置后 AUROC 可反转至 0.004–0.109。",
    "M3": "M3 视觉材料可能是生成图像；孤立图像/截图不予采信，须与 M2 时间线或 M4 现场交互交叉。",
    "M4": "M4 录音须告知同意、限期留存；合成语音可伪造，须结合现场交互与非母语/表达障碍的等价替代安排。",
    "M5": "M5 须有密钥链与合法授权；E3 显示 0.45 强度「染绿」即可让人类文本水印 FPR=1.000"
          "（Jaccard 仍 0.749），水印可被栽赃，须允许学生质疑并核验账号共用情况。",
    "M2": "M2 编辑轨迹属行为数据，坚持最小必要、用途限定、限期删除；"
          "不得因「无法提供过程材料」直接推定作弊。",
}


def decide(case: dict) -> dict:
    """按证据链一致性 + 反证优先规则给出流程状态。"""
    ev = case.get("evidence", [])
    m1 = [e for e in ev if e.get("modality") == "M1"]
    m1_abnormal = any(e.get("abnormal") for e in m1)

    # 独立、可核验、且明确指向异常的过程/交互证据（L2）
    l2_abnormal = [e for e in ev
                   if e.get("modality") in ("M2", "M4")
                   and e.get("abnormal") and e.get("independent") and e.get("verifiable")]
    # 反证：完整自洽的带时间戳过程证据
    rebuttal = [e for e in ev
                if e.get("modality") == "M2" and e.get("counterevidence")
                and e.get("verifiable")]
    contradictions = [e for e in ev if e.get("contradiction")]
    appeal = case.get("appeal_counterevidence", False)
    m5 = [e for e in ev if e.get("modality") == "M5" and e.get("abnormal")]
    m5_strong = [e for e in m5 if e.get("verifiable") and e.get("independent")]
    m5_weak = [e for e in m5 if not (e.get("verifiable") and e.get("independent"))]
    m3_only = [e for e in ev if e.get("modality") == "M3" and e.get("abnormal")]

    reasons: list[str] = []
    guards: list[str] = []
    state = "S0"

    if not m1_abnormal and not m5:
        state = "S0"
        reasons.append("M1 文本线索未触发异常，按正常作业归档；检测分数不写入任何疑点记录。")
    else:
        reasons.append("M1/M5 出现线索级异常，仅标记为「需复核」，不向学生推送判定结论。")
        guards.append(GUARDS["M1"])

        # 反证优先：矛盾、申诉反证、完整过程证据，任一成立即撤销疑点
        if contradictions:
            state = "S2"
            reasons.append("存在与线索相矛盾的独立证据（%s），按「矛盾即有利于学生」处理，记录不确定性。"
                           % ", ".join(e.get("modality", "?") + ":" + e.get("label", "") for e in contradictions))
        elif appeal:
            state = "S2"
            reasons.append("陈述/申诉阶段给出可核查反证，撤销疑点并留痕。")
        elif rebuttal:
            state = "S2"
            reasons.append("存在完整、自洽、带时间戳的过程证据（M2），反证优先："
                           "一条可核验过程证据足以推翻任意多的文本线索高分。")
        elif l2_abnormal:
            state = "S3"
            reasons.append("存在独立一致的 L2 证据（%s），进入正式学术诚信流程，"
                           "须书面告知、给予陈述机会，并由教师 + 学术诚信负责人共同决议。"
                           % ", ".join(e.get("modality", "?") + ":" + e.get("label", "") for e in l2_abnormal))
            reasons.append("决议书须写明所依据的 L2/L3 证据、不确定性，以及为何不单独采信 M1。")
        elif m5_strong:
            state = "S3"
            reasons.append("存在可核验且来源独立的 L3 溯源证据（M5），作为强证据进入正式流程；"
                           "仍须给予陈述机会并排除账号共用。")
            guards.append(GUARDS["M5"])
        elif m5_weak:
            state = "S4"
            reasons.append("M5 阳性但缺密钥链/可核验授权，不得直接采信；"
                           "先核验溯源链与账号共用情况，并明确告知学生可质疑该证据。")
            guards.append(GUARDS["M5"])
        else:
            state = "S1"
            reasons.append("尚无独立一致的 L2/L3 证据；进入非惩罚性复核并补采过程材料，"
                           "不得因「无法提供过程材料」推定作弊。")
        if m3_only and state in ("S1", "S3", "S4"):
            guards.append(GUARDS["M3"])
        if any(e.get("modality") == "M4" for e in ev):
            guards.append(GUARDS["M4"])
        if any(e.get("modality") == "M2" for e in ev):
            guards.append(GUARDS["M2"])

    return {
        "id": case.get("id"),
        "title": case.get("title"),
        "state": state,
        "state_label": STATES[state],
        "m1_abnormal": m1_abnormal,
        "n_independent_l2": len(l2_abnormal),
        "n_modalities": len({e.get("modality") for e in ev}),
        "reasons": reasons,
        "guards": guards,
    }


def render(results: list[dict], src: str) -> str:
    cnt = Counter(r["state"] for r in results)
    L = ["# 多模态研判流程原型 · 演示输出", "",
         f"来源：`{src}`；案例数 {len(results)}；规则见 `docs/06` 第 3 节。",
         "",
         "> 本程序是**流程合规检查器**：只输出流程状态与理由，不输出 AI 概率、不自动作出处分。"
         "最终决议由教师 + 学术诚信负责人署名作出。", "",
         "## 状态分布", "",
         "| 状态 | 含义 | 案例数 |", "|---|---|---|"]
    for s, lab in STATES.items():
        L.append(f"| {s} | {lab} | {cnt.get(s, 0)} |")
    L += ["", "## 逐案判定", ""]
    for r in results:
        L += [f"### {r['id']} · {r['title']}", "",
              f"- **状态**：`{r['state']}` — {r['state_label']}",
              f"- M1 异常：{r['m1_abnormal']}｜独立一致 L2 证据数：{r['n_independent_l2']}｜涉及模态数：{r['n_modalities']}",
              "", "**判定理由**", ""]
        L += [f"{i}. {x}" for i, x in enumerate(r["reasons"], 1)]
        if r["guards"]:
            L += ["", "**护栏提示**", ""] + [f"- {x}" for x in r["guards"]]
        L += [""]
    L += ["## 边界", "",
          "- 不做加权打分：权重无标定依据，会把不可采信的 M1 隐式变成证据；",
          "- 多个检测器共享评分内核，相关误差不独立，合起来仍只算 M1 一个模态；",
          "- 合成图像/语音、水印栽赃、账号共用均可能造成「多模态一致」的假象，",
          "  因此要求来源独立、可核验，并保留反证优先与申诉通道。", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="多模态研判流程原型（流程合规检查器）")
    ap.add_argument("--case", default="data/review_cases.json", help="证据清单 JSON")
    ap.add_argument("--demo", action="store_true", help="使用内置案例文件并在终端打印摘要")
    ap.add_argument("--out", default=None, help="Markdown 报告输出路径")
    a = ap.parse_args()

    p = ROOT / a.case
    cases = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(cases, dict):
        cases = cases.get("cases", [])
    results = [decide(c) for c in cases]
    text = render(results, a.case)

    out = ROOT / a.out if a.out else None
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    cnt = Counter(r["state"] for r in results)
    print(f"案例 {len(results)} 个，状态分布：{dict(cnt)}")
    for r in results:
        print(f"  {r['id']:<6} {r['state']}  {r['title']}")
    if out:
        print("报告：" + str(out))
    elif a.demo:
        print("\n" + text[:1500])


if __name__ == "__main__":
    main()
