"""通用工具：分词、随机性、IO。所有文本统一小写词级分词，便于复现。"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[.,;:!?()\"'\-—]", re.I)
SENT_RE = re.compile(r"(?<=[.!?])\s+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def sent_split(text: str) -> list[str]:
    return [s.strip() for s in SENT_RE.split(text.strip()) if s.strip()]


def set_seed(seed: int = 20261229) -> None:
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def save_json(obj, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str | Path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_csv(rows: list[dict], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def paths():
    return {
        "root": ROOT,
        "corpus": ROOT / "data" / "corpus",
        "data": ROOT / "data",
        "results": ROOT / "results",
        "figures": ROOT / "results" / "figures",
        "docs": ROOT / "docs",
    }
