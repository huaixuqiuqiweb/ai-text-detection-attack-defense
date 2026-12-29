"""「去 AI 味」辅助工具 —— 写作质量诊断 + 修改建议 + AI 使用声明草稿。

定位（重要）：这是**面向作者与教师的写作辅助/透明化工具**，不是检测器规避器。
  · 不计算、不输出「AI 生成概率」；
  · 不针对任何检测器做分数优化，不提供 --evade / --bypass 一类能力；
  · 不承诺「不可检测」，不做隐蔽改写；
  · 所有建议都指向可核查的写作质量：具体细节、来源、个人论证、句式变化；
  · 附带 AI 使用声明草稿，把「是否使用 AI」转为可披露、可复核的过程记录。

运行：
  python -m src.humanizer --demo
  python -m src.humanizer --input draft.txt --out report.md
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .utils import paths

CN_Cliches = [
    "综上所述", "值得注意的是", "总而言之", "总的来说", "从整体来看", "不可忽视",
    "首先", "其次", "最后", "不仅", "而且", "在当今", "背景下", "发挥着", "重要作用",
    "具有重要意义", "提供了", "参考", "共同构成", "折射出", "赋能", "抓手", "闭环",
    "维度", "生态", "深度融合", "持续优化", "显著提升", "有效提升", "系统性", "全面",
    "在一定程度", "多方因素", "良性互动", "动态平衡", "不失为", "旨在", "致力于",
]
CN_Vague = ["研究表明", "相关研究指出", "有学者认为", "普遍认为", "业内普遍",
            "数据显示", "众所周知", "有人认为", "据报道"]
EN_Cliches = ["in conclusion", "it is worth noting", "furthermore", "moreover",
              "overall", "plays a crucial role", "underscores", "highlights",
              "not only", "but also", "in today's", "significantly", "comprehensive"]
SENT_RE = re.compile(r"[。！？!?；;\n]+")
CN_CHAR = re.compile(r"[\u4e00-\u9fff]")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_RE.split(text) if s.strip()]


def _is_cn(text: str) -> bool:
    return len(CN_CHAR.findall(text)) > len(text) * 0.15


def analyze(text: str) -> dict:
    sents = _sentences(text)
    lens = [len(s) for s in sents] or [0]
    cn = _is_cn(text)
    if cn:
        units = CN_CHAR.findall(text)
        ttr = len(set(units)) / max(1, len(units))
        bigrams = [units[i:i + 2] for i in range(len(units) - 1)]
        diversity = len(set(map(tuple, bigrams))) / max(1, len(bigrams))
    else:
        words = re.findall(r"[a-zA-Z']+", text.lower())
        ttr = len(set(words)) / max(1, len(words))
        diversity = ttr
    cliche_list = CN_Cliches if cn else EN_Cliches
    cliche_hits = sum(text.count(w) for w in cliche_list)
    vague_hits = sum(text.count(w) for w in CN_Vague) if cn else 0
    n = max(1, len(text))
    specifics = {
        "numerals": len(re.findall(r"\d+(?:\.\d+)?%?", text)),
        "first_person": len(re.findall(r"我|我们|I |we |my ", text)),
        "citations": len(re.findall(r"\[\d+\]|（\d{4}）|\(\d{4}\)|《[^》]+》", text)),
        "time_place": len(re.findall(r"昨天|上周|去年|当时|现场|图书馆|实验室|年\d{1,2}月|\d{4}年", text)),
    }
    return {
        "language": "zh" if cn else "en",
        "n_chars": len(text),
        "n_sentences": len(sents),
        "mean_sent_len": round(float(sum(lens) / len(lens)), 2),
        "sent_len_cv": round(float((sum((l - sum(lens) / len(lens)) ** 2 for l in lens) /
                                    len(lens)) ** 0.5 / (sum(lens) / len(lens) + 1e-6)), 3),
        "type_token_ratio": round(float(ttr), 4),
        "bigram_diversity": round(float(diversity), 4),
        "cliche_density_per_1k": round(1000.0 * cliche_hits / n, 2),
        "vague_attribution_per_1k": round(1000.0 * vague_hits / n, 2),
        "specificity": specifics,
        "specificity_score": round(min(1.0, sum(specifics.values()) / max(1, len(sents)) * 0.5), 3),
        "cliche_examples": [w for w in cliche_list if w in text][:12],
        "vague_examples": [w for w in CN_Vague if w in text][:8] if cn else [],
        "disclaimer": "以上为写作质量指标，不是 AI 生成概率，不构成学术诚信判定依据。",
    }


def suggest(a: dict) -> list[dict]:
    out = []
    if a["sent_len_cv"] < 0.35 and a["n_sentences"] >= 4:
        out.append({"issue": "句式过于整齐", "evidence": f"句长变异系数 {a['sent_len_cv']}",
                    "advice": "把一个长论断拆成短句，或在某处补一句带具体场景的说明；"
                              "目的是让节奏服务于论证，而不是刻意制造随机感。"})
    if a["cliche_density_per_1k"] > 8:
        out.append({"issue": "模板化连接/评价语偏密",
                    "evidence": f"{a['cliche_density_per_1k']}/千字，例：{'、'.join(a['cliche_examples'][:5])}",
                    "advice": "删掉不承载信息的「综上所述/值得注意的是」类过渡；"
                              "把「发挥重要作用」换成它到底起了什么作用、在哪一步起作用。"})
    if a["vague_attribution_per_1k"] > 1.5:
        out.append({"issue": "模糊归因未给来源", "evidence": "、".join(a["vague_examples"]),
                    "advice": "为「研究表明」补上具体文献与页码；无来源则改写成自己的观察或明确的不确定表述。"})
    if a["specificity_score"] < 0.35:
        out.append({"issue": "可核查细节不足",
                    "evidence": f"数字/引文/时间地点/第一人称合计 {sum(a['specificity'].values())} 处",
                    "advice": "补入真实做过的事：哪次实验、哪组数据、哪一步返工、当时的判断依据。"
                              "具体细节既提升质量，也让写作过程可复核。"})
    if (a["language"] == "zh" and a["bigram_diversity"] < 0.90) or \
       (a["language"] == "en" and a["type_token_ratio"] < 0.30):
        out.append({"issue": "用词重复度偏高",
                    "evidence": f"二元字组多样性 {a['bigram_diversity']} / TTR {a['type_token_ratio']}",
                    "advice": "检查是否在反复使用同一组抽象名词；用具体对象替换部分抽象概括。"})
    if not out:
        out.append({"issue": "未发现明显模板化问题", "evidence": "各项指标处于常见区间",
                    "advice": "保持现有写法；重点转向论点、证据与引用的核查。"})
    return out


def declaration(meta: dict) -> str:
    return f"""## AI 使用声明（草稿，需作者本人确认后提交）

- 作业/文稿：{meta.get('title', '（待填）')}
- 作者：{meta.get('author', '（待填）')}
- 使用过的 AI 工具：{meta.get('tools', '（如无，填「未使用」）')}
- 使用环节：{meta.get('stages', '（如：构思 / 资料检索 / 语言润色 / 代码调试 / 未使用）')}
- 是否对 AI 输出做过实质修改：{meta.get('modified', '（待填）')}
- 修改与核查说明：{meta.get('notes', '（待填）')}

本人确认：以上内容为对写作过程的如实描述，AI 检测结果不作为此项声明的替代或反证。
教师如存疑，建议结合草稿历史、口头问答与过程性材料综合复核。
"""


def render(text: str, meta: dict | None = None) -> str:
    a = analyze(text)
    lines = ["# 「去 AI 味」写作诊断报告", "",
             "> 本工具是**写作质量与透明度辅助**，不输出 AI 概率、不优化任何检测器分数、"
             "不承诺「不可检测」。诊断结果不能用于认定作弊。", "",
             "## 1. 文本指标", "",
             "| 指标 | 值 | 含义 |", "|---|---|---|",
             f"| 语言 | {a['language']} | — |",
             f"| 字符数 | {a['n_chars']} | — |",
             f"| 句数 | {a['n_sentences']} | — |",
             f"| 平均句长 | {a['mean_sent_len']} | — |",
             f"| 句长变异系数 | {a['sent_len_cv']} | 过低说明句式整齐 |",
             f"| 字/词级多样性 | {a['type_token_ratio']} | 过低说明用词重复 |",
             f"| 二元字组多样性 | {a['bigram_diversity']} | 中文重复度参考 |",
             f"| 模板化表达密度 | {a['cliche_density_per_1k']} /千字 | 套语、评价性连接词 |",
             f"| 模糊归因密度 | {a['vague_attribution_per_1k']} /千字 | 无出处的研究表明类表述 |",
             f"| 具体性得分 | {a['specificity_score']} | 数字/引文/时间地点/第一人称 |",
             "", "## 2. 修改建议（面向写作质量）", ""]
    for i, s in enumerate(suggest(a), 1):
        lines += [f"**{i}. {s['issue']}**  ", f"- 依据：{s['evidence']}  ",
                  f"- 建议：{s['advice']}", ""]
    lines += ["## 3. 边界与伦理提示", "",
              "- 检测器会误报（尤其对非母语/受限表达、格式规范的学术写作），也会漏报；",
              "- 任何「改写以降低 AI 分数」的做法都会把注意力从内容质量转移到对抗检测，"
              "且可能被解释为隐瞒，本工具不提供此类能力；",
              "- 更稳妥的做法是保留过程材料（草稿、修改历史、文献笔记）并如实声明 AI 使用。",
              "", declaration(meta or {}),
              "", "## 4. 机器可读结果", "", "```json",
              json.dumps(a, ensure_ascii=False, indent=2), "```", ""]
    return "\n".join(lines)


DEMO = """综上所述，人工智能技术在当代教育背景下发挥着日益重要的作用。
值得注意的是，相关技术的广泛应用不仅提升了教学效率，而且为学习者提供了个性化的支持。
研究表明，智能化工具能够显著提升学习成效，同时也带来了学术诚信方面的挑战。
首先，需要建立完善的管理机制；其次，应当加强师生的数字素养；最后，应当推动多方协同，
共同构成良性的教育生态。总体而言，只有在规范与创新的动态平衡中，才能实现技术的可持续赋能。
"""


def main():
    ap = argparse.ArgumentParser(description="写作质量诊断与 AI 使用声明辅助工具")
    ap.add_argument("--input", help="待诊断文本文件路径（UTF-8）")
    ap.add_argument("--out", help="报告输出路径（Markdown）")
    ap.add_argument("--demo", action="store_true", help="使用内置演示文本")
    ap.add_argument("--title", default="（待填）")
    ap.add_argument("--author", default="（待填）")
    a = ap.parse_args()
    text = DEMO if a.demo else (Path(a.input).read_text(encoding="utf-8") if a.input else None)
    if not text:
        ap.error("需提供 --input 或 --demo")
    report = render(text, {"title": a.title, "author": a.author})
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(report, encoding="utf-8")
        print(f"报告已写入 {a.out}")
    else:
        print(report)


if __name__ == "__main__":
    main()
