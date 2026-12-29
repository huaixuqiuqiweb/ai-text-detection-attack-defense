# 文本 AI 检测、去 AI 特征攻防研究

可复现的实验仓库：开源检测器原理调研 → 大模型文本检测实验 → 「去 AI 味」改写对照实验
→ 缺陷与伦理分析 → 辅助工具设计 → 教师端综合判定思路。

> **一句话结论**：AI 检测分数与水印结果都只能作为"需要复核的线索"，
> 不能作为认定作弊的证据；误报、漏报、被绕过、被伪造同时存在，
> 且理论上存在不可检测性上界。

---

## 快速复现

```bash
python -m pip install -r requirements.txt
python -m src.run_experiment          # E1–E4 对照实验，产出 results/ 全部原始数据
python -m src.run_decoding            # E5 多解码配置分别检测实验
python -m src.make_charts             # 9 张对比图 + figures/index.html
python -m src.humanizer --demo --out results/humanizer_demo_report.md
python -m src.multimodal_review --case data/review_cases.json --out results/multimodal_review_demo.md
```

`--quick`（`python -m src.run_experiment --quick`）为缩减样本的冒烟流程。
语料已随仓库保存在 `data/corpus/`，无需联网即可复现。固定随机种子 20261229。

## 目录

```
src/
  utils.py            分词、IO、随机种子
  language_model.py   词级插值 4-gram 代理 LLM（生成 + 打分内核）
  watermark.py        KGW 软红名单水印：绿名单偏置 + z 检验（精确实现）
  corpus.py           语料加载、训练/测试隔离、分层样本集
  detectors.py        8 个原理级检测器 + 监督式文体分类器
  attacks.py          10 种「去 AI 味」/ 规避手段 + 递归改写
  metrics.py          AUROC / TPR@FPR / 混淆矩阵 / 保真度 / bootstrap CI
  run_experiment.py   E1–E4 主实验（一键复现、全量落盘）
  run_decoding.py     E5 多解码配置分别检测实验
  make_charts.py          对比图表与汇总 HTML
  humanizer.py            「去 AI 味」写作质量与透明度辅助工具（CLI）
  multimodal_review.py    多模态研判流程原型（流程合规检查器）
data/corpus/              3 本 Gutenberg 公版书（真实人类文本）
data/samples.json         分层样本集
data/review_cases.json    多模态研判演示证据清单
results/                  E1–E5 原始 CSV/JSON、图表、演示报告、运行日志
docs/
  01_原理调研.md
  02_实验设计与数据.md
  03_风险与伦理分析报告.md
  04_去AI味辅助工具设计.md
  05_参考文献.md
  06_多模态研判流程设计.md
SUBMISSION.md             按评分项逐项对照的提交索引
LICENSE / CITATION.cff / .gitignore   开源就绪文件
```

## 实验设计摘要

| 实验 | 内容 | 主要输出 |
|---|---|---|
| E1 | 8 个检测器 × 80 人类 / 80 机器文本，含方向校准与 5%/1%FPR 固定阈值 | `E1_baseline.csv`, `E1_metrics.json` |
| E2 | 10 种规避条件 × 8 检测器 × 机器与人类文本对照（固定阈值、不重校准），含保真度 | `E2_attack_scores.csv`, `E2_summary.csv` |
| E3 | KGW 水印基线、10 种攻击下的 z 衰减、5 档水印伪造（spoofing） | `E3_*.csv`, `E3_summary.json` |
| E4 | 人类文本按词汇复杂度分层的误报差异 | `E4_bias.csv`, `E4_summary.json` |
| E5 | 5 种解码配置（代理不同模型）× 8 检测器，沿用 E1 阈值不重校准 | `E5_decoding_*.csv`, `E5_decoding_summary.json` |

检测器：`gltr_top10`、`logrank`、`perplexity`、`burstiness`、`detectgpt`、
`fast_detectgpt`、`binoculars`、`supervised`，外加独立的水印 z 检验。

## 关键发现（详见 docs/02、docs/03）

- **白盒上界**：生成与评分共用同一代理模型时多数检测器 AUROC 近 1.0；
  这是最有利于检测器的设定，真实黑盒只会更差。
- **改写打穿曲率/排名类**：词汇重采样让 `gltr_top10` 从 0.988 掉到 0.000、
  `fast_detectgpt` 从 1.000 掉到 0.000；递归 5 轮后曲率/排名类全部归零。
  AUROC 仍近 1.0，但上线阈值已完全失效。
- **"抗打"是假象**：`supervised` 召回恒 1.0，代价是人类文本经同样改写后误报率
  从 5% 飙到 92.5%——判定边界整体漂移，等于大规模冤枉。
- **换解码策略即可绕过**：E5 中仅去掉 top-k 截断、不改一个词，
  8 个检测器召回全部归零、AUROC 反转到 0.004–0.109；检测器记住的是采样习惯而非"机器性"。
- **水印可被抹除**：KGW 平均 z 从 12.45 降到 2.30，检出率 1.0 → 0.042（递归 5 轮），
  与 Sadasivan et al. 报告的 99.8% → 9.7% 方向一致。
- **水印也可被栽赃**：仅用公开哈希规则推断绿名单，把人类文本部分词"染绿"（0.45 强度），
  可使 100% 的人类文本被判带水印，而词面 Jaccard 仍 0.749。
- **误报有群体性**：非母语/受限表达、规范化学术写作最易被误判（Liang et al.）；
  本项目 E4 用词汇复杂度分层复现了阈值失配。

## 交付清单（对应提交要求）

| 要求 | 交付物 |
|---|---|
| 实验脚本 | `src/*.py`，`run_experiment.py` / `make_charts.py` 一键复现 |
| 对照测试数据 | `results/E1–E5_*.csv` / `*.json`、`data/samples.json` |
| 对比图表 | `results/figures/fig1–fig9*.png` + `index.html` |
| 风险与伦理分析报告 | `docs/03_风险与伦理分析报告.md`（含缺陷、技术边界、教师端判定） |
| 参考文献 | `docs/05_参考文献.md`（32 条，区分一手/二手/官方/自产） |
| 附加 | `docs/01` 原理调研、`docs/02` 实验设计、`docs/04` 工具设计、`docs/06` 多模态研判流程、`src/humanizer.py` 与 `src/multimodal_review.py` 可运行工具、`SUBMISSION.md` 评分对照索引 |

## 开源仓库

**已托管**：https://github.com/huaixuqiuqiweb/ai-text-detection-attack-defense
（public，主分支 `main`）。

仓库含开源就绪结构（`LICENSE`：代码 MIT / 文档与数据 CC BY 4.0、`.gitignore`、
`CITATION.cff`、可复现命令与数据字典）；`data/corpus/` 的公版书来源与
再分发注意事项见 `LICENSE` 第 3 节。

## 方法与伦理边界

- 代理语言模型是**词级 n-gram**，不是 Transformer 大模型；绝对数值不可外推到商用 LLM。
- 主实验为英文公版书语料；中文样本仅作定性演示，不进入统计推断。
- 规避手段为规则化 token 级近似，保真度低于真实 DIPPER/商用 humanizer，
  且未实现优化式自适应攻击——**本实验低估攻击方能力**。
- 辅助工具不提供检测规避能力、不输出 AI 概率、不承诺"不可检测"；
  其定位是写作质量诊断与 AI 使用声明。
- 检测分数、水印 z 值均不得单独用于学术诚信认定；推荐流程见 `docs/03` 第 4 节。
