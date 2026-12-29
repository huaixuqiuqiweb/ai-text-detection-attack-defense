"""语料与分层样本集构建。

真实人类文本来自 Project Gutenberg 公版书（英文）；训练段与测试段严格隔离，
避免语言模型在评分时「见过」人类测试样本。中文样本为项目组构造的演示样本，
仅用于跨语言定性对照，不进入统计推断（见 docs/02）。
"""
from __future__ import annotations

import random
import re
from pathlib import Path

from .utils import paths, save_json, tokenize

GUTENBERG_FILES = ["austen_pride.txt", "darwin_voyage.txt", "twain_tom.txt"]

CN_HUMAN_DEMO = [
    "昨天下午没课，我在图书馆三楼靠窗那排坐了一整个下午。窗外的梧桐叶被风翻得哗啦响，看的却没几页。后来索性把书合上，看楼下有人推着小车卖烤红薯。",
    "说实话这个实验我做了三遍才成。前两次都是水浴温度没控住，一超过六十度颜色就发灰。第三回我干脆拿了两个温度计对着看，才算稳住。",
    "我妈总说我写东西爱绕弯子。她这话不假，我确实习惯先把不相干的细节铺一遍，再慢慢绕到正题上，可能是小时候写日记养出来的毛病。",
    "食堂二楼那家窗口这学期换了师傅，番茄炒蛋明显咸了。我们几个商量着要不要去跟阿姨提一句，最后谁也没去，只是每次都多打半碗饭。",
    "关于要不要把这段删掉，我犹豫了挺久。留着显得啰嗦，删了前后又接不上。后来是拿红笔在打印稿上划了两道，才决定改成一个短句带过去。",
    "地铁上碰见一个背琴盒的小孩，大概小学三年级，琴盒比他半个身子还宽。他一路都在跟旁边的人讲今天老师夸了哪一句，讲了四站。",
    "这本诗集我买回来两年，真正翻完的只有前三十页。倒不是不好，是每次读到某几句就得停下来想会儿别的，一走神就搁下了。",
    "我们组分工其实挺乱的，谁有空谁补上。数据那块本来是小陈负责，他后来去实习，剩下的一半是我用周末一点点补的，格式对不上又返工了一次。",
    "我不太同意把这段算作结论。样本就十二个，还全是同一个人做的，能说明的顶多是这个条件下有这个趋势，再往外推就该小心了。",
    "老家那条巷子拆了一半，剩下半截还能看出原来的青石板。我去年回去特意走了一趟，发现拐角那家剃头铺居然还在，只是招牌换成塑料的了。",
    "写这段的时候我卡了差不多一礼拜。不是没材料，是材料太多，不知道从哪头说起。最后干脆按时间顺序硬着头皮往下捋，反倒顺了。",
    "雨下到后半夜才停，早上出门台阶上还积着水。楼下那只橘猫照旧蹲在车棚顶上，看见我抬头，也没动，就眯着眼。",
]

CN_AI_DEMO = [
    "首先，图书馆作为知识传播的重要场所，在当代大学生的学术成长过程中发挥着不可替代的作用。其安静的环境与丰富的馆藏资源，共同构成了有利于深度思考的学习空间。",
    "综上所述，温度控制是本实验成功的关键变量之一。通过引入双重监测机制，不仅有效提升了数据的稳定性，也为后续重复实验提供了可操作的方法论参考。",
    "值得注意的是，个人写作风格的形成往往受到早期习惯、教育背景与阅读经验等多重因素的共同影响，因此应当在更广阔的语境中加以理解。",
    "从整体来看，餐饮服务质量的持续改进需要建立长效的反馈机制，兼顾学生诉求与管理效率，从而实现供需双方的良性互动与共同优化。",
    "在文本结构层面，删减冗余段落有助于提升论述的紧凑性，但同时须兼顾上下文衔接的连贯度，避免因信息缺失导致逻辑链条出现断裂。",
    "城市轨道交通为不同年龄段的市民提供了便捷的出行方式，也承载着丰富的日常生活场景，折射出城市公共空间的包容性与人文温度。",
    "诗歌阅读是一种高度个体化的审美活动，其节奏并不必然指向完成度，反而常在停顿与走神之间生成独特的理解路径与意义空间。",
    "团队协作的效率在很大程度上依赖于任务分配的清晰度与沟通机制的及时性，灵活补位虽能缓解短期压力，却也可能带来标准不一致的风险。",
    "基于当前样本规模与采集条件的限制，本研究倾向于将上述发现表述为一种初步趋势，而非具备普遍解释力的确定性结论。",
    "城市更新过程中，历史街区的保护与活化始终是兼具文化价值与现实难度的议题，需要在记忆留存与功能迭代之间寻求动态平衡。",
    "写作阻滞往往并非源于素材匮乏，而更多来自信息组织层面的选择困难；采用线性叙事框架，不失为一种降低认知负荷的有效策略。",
    "雨后清晨的街景呈现出别样的静谧氛围，光线、积水与滞留的小动物共同构成一幅富有层次感的生活画面，令人感受到日常之美。",
]


def _clean_gutenberg(raw: str) -> str:
    m = re.search(r"\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", raw, re.I | re.S)
    if m:
        raw = raw[m.end():]
    m = re.search(r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", raw, re.I)
    if m:
        raw = raw[:m.start()]
    return raw


def load_paragraphs() -> list[tuple[str, str]]:
    out = []
    for name in GUTENBERG_FILES:
        p = paths()["corpus"] / name
        if not p.exists():
            continue
        raw = _clean_gutenberg(p.read_text(encoding="utf-8", errors="ignore"))
        for para in re.split(r"\n\s*\n", raw):
            para = " ".join(para.split())
            toks = tokenize(para)
            if 40 <= len(toks) <= 400 and len(set(toks)) > 18:
                out.append((name, para))
    return out


def _assemble(paragraphs: list[tuple[str, str]], n_samples: int, target: int,
              rng: random.Random) -> tuple[list[dict], list[str]]:
    """把若干段落拼成 target 词左右的样本；返回样本与训练用剩余段落。"""
    idx = list(range(len(paragraphs)))
    rng.shuffle(idx)
    samples, used = [], set()
    cur, cur_src = [], None
    for i in idx:
        src, para = paragraphs[i]
        toks = tokenize(para)
        if cur_src is not None and src != cur_src:
            continue
        cur_src = src
        cur.extend(toks)
        used.add(i)
        if len(cur) >= target:
            samples.append({"text": " ".join(cur[:target]), "source": src,
                            "group": "human", "domain": src.split("_")[0]})
            cur, cur_src = [], None
            if len(samples) >= n_samples:
                break
    train_texts = [paragraphs[i][1] for i in range(len(paragraphs)) if i not in used]
    return samples, train_texts


def build_samples(n_human: int = 120, target_tokens: int = 200, seed: int = 20261229):
    rng = random.Random(seed)
    paras = load_paragraphs()
    # 训练/测试隔离：先留出 30% 段落专供人类测试样本
    idx = list(range(len(paras)))
    rng.shuffle(idx)
    split = int(len(paras) * 0.70)
    train_paras = [paras[i] for i in idx[:split]]
    test_paras = [paras[i] for i in idx[split:]]
    human, _ = _assemble(test_paras, n_human, target_tokens, rng)
    train_texts = [p for _, p in train_paras]
    prefixes = []
    for _, p in train_paras[:400]:
        t = tokenize(p)
        if len(t) > 10:
            prefixes.append(t[:8])
    return human, train_texts, prefixes, paras


def save_samples(payload: dict) -> Path:
    p = paths()["data"] / "samples.json"
    save_json(payload, p)
    return p
