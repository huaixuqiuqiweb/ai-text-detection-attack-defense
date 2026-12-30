# -*- coding: utf-8 -*-
"""一键生成提交压缩包（可复现）。

    python -m src.make_package
    python -m src.make_package --out /path/to/submission.zip

默认输出到工作区根目录（ROOT 内），文件名固定，便于在 IDE 文件树中直接查看；
.gitignore 已排除 *.zip，故不会进入仓库或被推送。
包内根目录为「文本AI检测_去AI特征攻防研究_提交包/」，并生成 MANIFEST.csv 清单。
排除：.workbuddy/、__pycache__、*.pyc、dist/、*.zip、.git/、临时文件。
"""
from __future__ import annotations

import argparse
import csv
import io
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = "文本AI检测_去AI特征攻防研究_提交包"

EXCLUDE_DIRS = {".workbuddy", "__pycache__", "dist", ".git", ".venv", "venv",
                ".vscode", ".idea", ".ipynb_checkpoints"}
# 对齐 .gitignore 的 *提交包*/ ：排除压缩包被预览工具解压出来的副本目录
EXCLUDE_DIR_KEYWORDS = ("提交包",)
EXCLUDE_SUFFIX = {".pyc", ".pyo", ".zip", ".tmp", ".cache"}

CATEGORY = {
    "src/": "实验脚本",
    "results/": "对照测试数据/图表",
    "data/": "样本与语料",
    "docs/": "报告与参考文献",
}


def category(rel: str) -> str:
    if rel.startswith("results/figures/"):
        return "对比图表"
    for k, v in CATEGORY.items():
        if rel.startswith(k):
            return v
    if rel in ("SUBMISSION.md", "README.md", "MANIFEST.csv"):
        return "提交索引/说明"
    if rel in ("LICENSE", "CITATION.cff", ".gitignore", "requirements.txt"):
        return "开源就绪/依赖"
    return "其他"


def collect() -> list[Path]:
    out = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        parts = set(p.relative_to(ROOT).parts[:-1])
        if parts & EXCLUDE_DIRS or p.suffix.lower() in EXCLUDE_SUFFIX:
            continue
        if any(any(k in part for k in EXCLUDE_DIR_KEYWORDS) for part in parts):
            continue
        if rel in ("MANIFEST.csv",):
            continue
        out.append(p)
    return out


def build(out_path: Path) -> None:
    files = collect()
    rows = []
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        rows.append((rel, p.stat().st_size, category(rel)))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n")
    w.writerow(["相对路径", "字节数", "类别"])
    w.writerows(rows)
    manifest = ("\ufeff" + buf.getvalue()).encode("utf-8")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            rel = p.relative_to(ROOT).as_posix()
            z.write(p, PKG_ROOT + "/" + rel)
        z.writestr(PKG_ROOT + "/MANIFEST.csv", manifest)

    with zipfile.ZipFile(out_path) as z:
        bad = z.testzip()
        names = z.namelist()
    size_mb = out_path.stat().st_size / 1024 / 1024
    total = sum(r[1] for r in rows)
    print(f"输出：{out_path}")
    print(f"条目：{len(names)}（文件 {len(files)} + MANIFEST.csv 1）｜原始 {total/1024/1024:.2f} MB"
          f" → 压缩 {size_mb:.2f} MB｜CRC 校验：{'OK' if bad is None else 'FAIL ' + bad}")
    from collections import Counter
    for k, v in Counter(r[2] for r in rows).items():
        print(f"  {k}: {v} 个文件")


def main() -> None:
    ap = argparse.ArgumentParser(description="生成提交压缩包")
    ap.add_argument("--out", default=str(ROOT / "文本AI检测_去AI特征攻防研究_提交包_20261229.zip"),
                    help="输出路径，默认工作区根目录内的固定文件名")
    a = ap.parse_args()
    build(Path(a.out))


if __name__ == "__main__":
    main()
