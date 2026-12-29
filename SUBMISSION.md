# 提交索引 · 按评分要求逐项对照

**项目**：文本 AI 检测、去 AI 特征攻防研究
**打包日期**：2026-12-29　**随机种子**：20261229　**复现**：无需联网，语料已随包保存

> 本包按开源仓库结构整理（含 `LICENSE`、`.gitignore`、`CITATION.cff`），
> 并已托管至 **https://github.com/huaixuqiuqiweb/ai-text-detection-attack-defense**（public，分支 `main`）。

---

## 一、提交内容（五项）

| 要求 | 交付位置 | 规模 |
|---|---|---|
| 实验脚本 | `src/*.py` | 15 个模块；`run_experiment.py` / `run_decoding.py` / `make_charts.py` / `user_lab.py` 一键复现 |
| 对照测试数据 | `results/*.csv` + `results/user_lab/*.csv`（19 个，共 **24 611 行**）、`*.json`（10 个）、`data/samples.json`、`data/review_cases.json`、`data/user_article_demo.txt`、`data/corpus/*.txt` | 约 5.0 MB |
| 对比图表 | `results/figures/fig1–fig10*.png`（10 张）+ `index.html` 汇总页 | 约 1.0 MB |
| 风险与伦理分析报告 | `docs/03_风险与伦理分析报告.md`（缺陷拆解、技术边界、伦理清单、教师端判定 7 步流程与"不要做"清单）；`docs/07` 第 6 节补充个人文章通道边界 | 约 12 KB + 8 KB |
| 参考文献 | `docs/05_参考文献.md` | 32 条，分一手论文 / 二手解读 / 官方规范 / 自产资料 |

附加材料：`docs/01_原理调研.md`、`docs/02_实验设计与数据.md`、`docs/04_去AI味辅助工具设计.md`、
`docs/06_多模态研判流程设计.md`、`docs/07_个人文章对抗检测实验.md`、
`results/humanizer_demo_report.md`、`results/multimodal_review_demo.md`、
`results/user_lab/U4_report.md`、运行日志 `results/run_full.log` /
`results/run_e5.log` / `results/run_user_lab.log`。

---

## 二、评分项对照

### 基础检测实验设计与实现（30 分）
- `docs/01` 调研 GLTR / GPTZero 类 / DetectGPT / Fast-DetectGPT / Binoculars / 监督式 / KGW 水印原理，附「原理级复现映射表」。
- `src/detectors.py` 实现 8 个检测器 + `src/language_model.py` 词级插值 4-gram 评分内核；`src/metrics.py` 提供 AUROC、TPR@1%/5%FPR、混淆矩阵、bootstrap CI、方向校准。
- `src/run_experiment.py` 的 **E1**：80 人类 / 80 机器文本，训练/测试段严格隔离，固定阈值与方向在校准集上确定、测试集不重校准；`src/run_decoding.py` 的 **E5**：5 种解码配置分别检测。
- 数据：`results/E1_baseline.csv`、`E1_metrics.json`、`E5_decoding_*.csv/json`；图 `fig1_baseline.png`、`fig9_decoding.png`。
- 基线：7/8 检测器 AUROC≈1.0（白盒上界），`burstiness` 仅 0.586——已明确标注为对检测器最有利的设定。
- `src/user_lab.py` 把同一协议扩展到**任意输入文章**：中英文 token 化适配、训练/测试切块隔离、可配置插入词表避免 OOV 伪影；`results/user_lab/E1_*` 为个人文章通道基线（详见 `docs/07`）。

### 规避方案对照测试与数据分析（30 分）
- `src/attacks.py`：10 种「去 AI 味」/ 规避手段（词汇重采样、句法改写、表面扰动、突发性注入、递归改写多轮、风格提示等）；`src/watermark.py` 精确实现 KGW 绿名单偏置 + z 检验。
- **E2**：10 攻击 × 8 检测器 × 机器/人类文本对照（12 800 行长表），固定 E1 阈值不重校准，同时记录保真度（Jaccard / 3-gram 保留率 / 长度比）。
- **E3**：水印基线、10 种攻击下 z 衰减、5 档水印伪造（spoofing）。
- 数据：`E2_attack_scores.csv`、`E2_fidelity.csv`、`E2_summary.csv/json`、`E3_*.csv/json`；图 `fig2`（攻击热力图）、`fig3`（递归衰减）、`fig4`（水印）、`fig5`（伪造）、`fig6`（效用-保真权衡）、`fig8`（分布漂移）。
- 关键结论：词汇重采样使 `gltr_top10` 0.988→0.000、`fast_detectgpt` 1.000→0.000；递归 5 轮后曲率/排名类全归零而 AUROC 仍近 1.0（**指标与判定脱节**）；`supervised` 召回恒 1.0 的代价是人类文本 FPR 5%→**92.5%**（抗打假象）；KGW z 12.45→2.30、检出率 1.0→0.042；0.45 强度「染绿」使人类文本水印 FPR=**100%**（Jaccard 仍 0.749，即水印可被栽赃）；E5 仅去掉 top-k 截断即让 8 个检测器召回全部归零、AUROC 反转到 0.004–0.109。
- **个人文章通道（新增，`docs/07` / `fig10`）**：传入自己的中文文章后跑同一套 10 攻击 × 8 检测器对照，
  `results/user_lab/U2_user_view.csv` 给出误报反噬、绕过成功率与分数漂移三个视角。
  实测：改写没帮到自己的文章，用户文章误报率 0.091 → 递归 5 轮后 `perplexity`/`supervised` **1.000**；
  水印仍可擦除（z 6.76→1.26、检出率 1→0）与栽赃（0.60 强度误判 0.545）；
  分数漂移可达 ±2 以上但阈值未必跨越——再次说明「指标与判定脱节」。
  同时，中文通道未复现英文通道的「召回归零」，说明**换语言/表示形式即改变检测器行为**。

### 多模态研判流程设计（20 分）
- `docs/06_多模态研判流程设计.md`：M1 文本线索 / M2 写作过程时序 / M3 视觉材料 / M4 语音与交互 / M5 平台溯源元数据的证据力分级；「证据链一致性 + 反证优先」状态机（含 Mermaid 流程图）、判定矩阵、7 步操作化流程与留痕字段、多模态特有风险护栏。
- `src/multimodal_review.py` + `data/review_cases.json` + `results/multimodal_review_demo.md`：可运行原型，9 个演示案例输出流程状态与理由，**不输出 AI 概率、不自动处分**。
- 与 `docs/03` 第 4 节三层证据链（L1 线索 / L2 过程 / L3 溯源）互补；核心原则：**检测分数只作复核触发器，不能仅凭检测结果认定作弊**。

### 风险、伦理与边界分析（20 分）
- `docs/03`：误报 / 漏报 / 易被绕过三类缺陷的实证拆解（含本项目数据与公开论文对照）、技术边界、伦理风险清单、7 步判定流程与「不要做」清单、改评价设计的根本替代。
- `docs/01` 第 4.3 节（不可检测性上界）、`docs/04` 第 5 节（辅助工具滥用防护）、`docs/06` 第 5 节（合成模态攻击、反向栽赃、隐私叠加、能力偏差）、`docs/07` 第 6 节（个人文章通道的用途限定、隐私、不可外推）补充。
- `docs/04` + `src/humanizer.py`：「去 AI 味」辅助工具定位为**写作质量诊断 + AI 使用声明**，不提供检测规避能力、不输出 AI 概率、不承诺"不可检测"。

### 拓展（可选，最多 +10）
- E5 多解码配置分别检测实验（代理「不同模型」）+ 水印欺骗/栽赃攻击 + bootstrap 置信区间 + 10 张图与 HTML 汇总页 + 辅助工具 CLI + 多模态研判流程可运行原型 + **个人文章输入通道（中英文适配、可传自己的文章做对抗检测对照）** + 开源就绪文件（LICENSE / .gitignore / CITATION.cff）与已托管仓库。

---

## 三、复现

```bash
pip install -r requirements.txt
python -m src.run_experiment        # E1–E4，约 7 分钟
python -m src.run_decoding          # E5，约 3 分钟
python -m src.make_charts           # 10 张图 + figures/index.html
python -m src.humanizer --demo --out results/humanizer_demo_report.md
python -m src.multimodal_review --case data/review_cases.json --out results/multimodal_review_demo.md
python -m src.user_lab --input 我的文章.txt --title "…"   # 个人文章对抗检测对照（约 4 秒）
python -m src.make_package          # 重新生成提交压缩包
```

`python -m src.run_experiment --quick` 为缩减样本冒烟流程。固定种子 20261229，
`results/run_full.log` / `results/run_e5.log` / `results/run_user_lab.log` 为本次交付数据的实际运行日志。

---

## 四、技术边界（避免被误读）

- 环境无商用 LLM API，使用**词级插值 4-gram 代理模型**同时承担生成与白盒评分，属最有利于检测器的乐观上界；绝对数值**不可外推**到真实大模型。
- 主实验为英文 Gutenberg 公版书语料；`docs/07` 的个人文章通道另提供中文（字级 token）对照实验，
  与主实验词级设定的保真度等指标不可直接比较。
- 规避手段为规则化 token 级近似，未实现优化式自适应攻击，**低估攻击方能力**；
  个人文章通道不提供对真实商用检测器的规避能力、不输出 AI 概率、不判定作者。
- 所有规避实验均在合成/生成文本或构造的演示文章上进行，不含任何真实学生作业或个人数据；
  用户把自己的文章传进去时仅在本地计算，不联网、不上传第三方服务。
