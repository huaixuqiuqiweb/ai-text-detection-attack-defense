"""「去 AI 味」/ 规避手段的可复现实现（token 级中间表示）。

设计原则：所有替换候选都来自代理 LM 的词表/上下文候选，不引入 OOV 伪影，
这样检测分数的变化来自「统计指纹被改写」，而不是「检测器不认识这个词」。

A0 原始
A1 词汇重采样（LM 引导的近义/低频替换，对应「换词降 AI 味」）
A2 语序与句式改写（句序重排、话语标记插入、长句拆分）
A3 表面扰动（标点/排版/同形字，对应「加空格、特殊字符、改标点」）
A4 突发性注入（句长随机化 + 口语化插入语，对应「打破整齐句式」）
A5 递归改写（A1+A4+A2 多轮，对应 DIPPER/递归 paraphrasing 攻击）
A6 风格提示式重写（模拟「用更自然/更文学的语言重写」的自编辑提示）
"""
from __future__ import annotations

import numpy as np

from .language_model import NGramLM, BOS, UNK
from .utils import text_hash

PUNCT = {".", "!", "?", ",", ";", ":", "\"", "'", "-", "—", "(", ")"}
DISCOURSE = ["however", "in fact", "of course", "as it happens", "still", "anyway"]
COLLOQUIAL = ["i mean", "to be honest", "well", "actually", "sort of", "you know",
              "i think", "if i remember right", "as far as i can tell"]
CONNECTORS = ["therefore", "moreover", "furthermore", "in addition", "additionally",
              "overall", "in conclusion", "first", "second", "third"]

# 插入词表可配置：默认与上文一致（主实验行为不变）；个人文章通道（中文字级 token）
# 会换成从该文章词表内挑选的 token，避免插入 OOV 造成假象。
LEXICON = {"discourse": DISCOURSE, "colloquial": COLLOQUIAL, "connectors": CONNECTORS}


def set_lexicon(discourse=None, colloquial=None, connectors=None) -> None:
    if discourse is not None:
        LEXICON["discourse"] = list(discourse)
    if colloquial is not None:
        LEXICON["colloquial"] = list(colloquial)
    if connectors is not None:
        LEXICON["connectors"] = list(connectors)


def reset_lexicon() -> None:
    set_lexicon(DISCOURSE, COLLOQUIAL, CONNECTORS)


def _hist(lm: NGramLM, toks: list[str]):
    return [1] * lm.order + lm.encode(toks)


def _candidate(lm: NGramLM, toks: list[str], pos: int, rng, lo: int, hi: int,
               exclude: set | None = None) -> str | None:
    hist = _hist(lm, toks)
    ctx = tuple(hist[pos:pos + lm.order])
    cands = lm.top_candidates(ctx, max(hi + 2, 24))
    pool = [c for i, c in enumerate(cands) if lo <= i <= hi
            and c not in (UNK, BOS) and c not in PUNCT and c != toks[pos]]
    if exclude:
        pool = [c for c in pool if c not in exclude]
    if not pool:
        pool = [c for c in cands[2:20] if c not in (UNK, BOS) and c not in PUNCT
                and c != toks[pos]]
    return str(rng.choice(pool)) if pool else None


def a1_lexical(toks, lm, rng, strength=0.25, **kw):
    out = list(toks)
    n = max(1, int(len(out) * strength))
    positions = rng.choice(len(out), size=n, replace=False)
    for pos in positions:
        if out[int(pos)] in PUNCT:
            continue
        c = _candidate(lm, out, int(pos), rng, 4, 45)
        if c:
            out[int(pos)] = c
    return out


def _sentences(toks):
    segs, cur = [], []
    for t in toks:
        cur.append(t)
        if t in {".", "!", "?"}:
            segs.append(cur); cur = []
    if cur:
        segs.append(cur)
    return segs


def a2_syntax(toks, lm, rng, strength=0.5, **kw):
    out = list(toks)
    segs = _sentences(out)
    # 相邻句对交换
    for i in range(0, len(segs) - 1, 2):
        if rng.random() < strength:
            segs[i], segs[i + 1] = segs[i + 1], segs[i]
    flat = [t for s in segs for t in s]
    # 插入话语标记，打破连接词模式
    inserts = max(1, int(len(flat) * 0.012 * strength))
    for _ in range(inserts):
        pos = int(rng.integers(2, max(3, len(flat) - 2)))
        flat[pos:pos] = [str(rng.choice(LEXICON["discourse"]))]
    # 长句拆分
    for _ in range(max(1, int(len(flat) * 0.008 * strength))):
        pos = int(rng.integers(20, max(21, len(flat) - 20)))
        if flat[pos] not in PUNCT:
            flat.insert(pos, ".")
    return flat


def a3_surface(toks, lm, rng, strength=0.4, **kw):
    """表面扰动：标点替换/删减。字符层同形字由 surface_note 记录，不进入 token 评分。"""
    out = list(toks)
    swap = {",": ";", ";": ",", ".": ".", "!": ".", "?": ".", "\"": "'"}
    for i, t in enumerate(out):
        if t in swap and rng.random() < strength:
            out[i] = swap[t]
    idx = [i for i, t in enumerate(out) if t == ","]
    drop = set(rng.choice(idx, size=int(len(idx) * 0.35 * strength), replace=False).tolist()) if idx else set()
    return [t for i, t in enumerate(out) if i not in drop]


def a4_burstiness(toks, lm, rng, strength=0.6, **kw):
    out = list(toks)
    # 句长随机化：随机插入句点 / 删除句点
    for _ in range(int(len(out) * 0.02 * strength)):
        pos = int(rng.integers(8, max(9, len(out) - 8)))
        if out[pos] not in PUNCT:
            out.insert(pos, ".")
    dots = [i for i, t in enumerate(out) if t == "."]
    for i in sorted(rng.choice(dots, size=int(len(dots) * 0.20 * strength), replace=False).tolist(),
                    reverse=True) if dots else []:
        out.pop(int(i))
    # 口语化插入语
    for _ in range(max(1, int(len(out) * 0.010 * strength))):
        pos = int(rng.integers(2, max(3, len(out) - 2)))
        phrase = str(rng.choice(LEXICON["colloquial"])).split()
        out[pos:pos] = phrase
    return out


def a6_style_prompt(toks, lm, rng, strength=0.5, **kw):
    """模拟「用更自然/更文学的语言重写」的自编辑提示：抬高词汇意外度 + 个人化措辞。"""
    out = a1_lexical(toks, lm, rng, strength=0.35 * strength)
    for i, t in enumerate(out):
        if t in LEXICON["connectors"] and rng.random() < 0.7:
            c = _candidate(lm, out, i, rng, 20, 90)
            if c:
                out[i] = c
    for _ in range(max(1, int(len(out) * 0.010 * strength))):
        pos = int(rng.integers(3, max(4, len(out) - 3)))
        out[pos:pos] = str(rng.choice(LEXICON["colloquial"])).split()
    return out


ATTACK_FUNCS = {
    "A0_original": lambda toks, lm, rng, **kw: list(toks),
    "A1_lexical": a1_lexical,
    "A2_syntax": a2_syntax,
    "A3_surface": a3_surface,
    "A4_burstiness": a4_burstiness,
    "A6_style_prompt": a6_style_prompt,
}


def a5_recursive(toks, lm, rng, rounds=3, strength=0.45, **kw):
    out = list(toks)
    seq = [a1_lexical, a4_burstiness, a2_syntax]
    for r in range(rounds):
        f = seq[r % len(seq)]
        out = f(out, lm, rng, strength=strength * (0.7 + 0.1 * r))
    return out


def apply_attack(name: str, toks: list[str], lm: NGramLM, seed: int,
                 rounds: int = 0, strength: float = 0.45) -> list[str]:
    rng = np.random.default_rng(seed)
    if name.startswith("A5"):
        m = __import__("re").search(r"r(\d+)$", name)
        if m:
            rounds = int(m.group(1))
        return a5_recursive(toks, lm, rng, rounds=rounds, strength=strength)
    return ATTACK_FUNCS[name](toks, lm, rng, strength=strength)


ATTACK_LABELS = {
    "A0_original": "原始（对照）",
    "A1_lexical": "词汇重采样",
    "A2_syntax": "语序/句式改写",
    "A3_surface": "表面扰动",
    "A4_burstiness": "突发性注入",
    "A5_recursive_r1": "递归改写 1 轮",
    "A5_recursive_r2": "递归改写 2 轮",
    "A5_recursive_r3": "递归改写 3 轮",
    "A5_recursive_r5": "递归改写 5 轮",
    "A6_style_prompt": "风格提示式重写",
}
