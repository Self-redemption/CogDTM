#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarize CogDTM ablation training and re-evaluation outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_MANIFEST = SCRIPT_DIR / "configs" / "ablation_study" / "manifest.csv"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Summarize ablation/probe re-evaluation results.")
    ap.add_argument("--manifest", type=str, default=str(DEFAULT_MANIFEST))
    ap.add_argument("--output", type=str, default="", help="Defaults to <manifest_dir>/experiment_results.csv")
    return ap.parse_args()


def read_final_record(out_dir: Path) -> Dict[str, object]:
    for name in ("best_record.json", "final_record.json"):
        path = out_dir / name
        if path.is_file():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
    return {}


def first_float(row, *names: str) -> float:
    for name in names:
        if name in row and pd.notna(row[name]):
            return float(row[name])
    return float("nan")


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest).expanduser().resolve()
    output = Path(args.output).expanduser().resolve() if str(args.output).strip() else manifest_path.parent / "experiment_results.csv"
    manifest = pd.read_csv(manifest_path)
    rows = []

    for _, exp in manifest.iterrows():
        out_dir = Path(str(exp["out_dir"]))
        xlsx = out_dir / "reeval" / "dynamic_topic_eval.xlsx"
        record = read_final_record(out_dir)
        row = {
            "name": exp.get("name", ""),
            "kind": exp.get("kind", ""),
            "description": exp.get("description", ""),
            "config": exp.get("config", ""),
            "out_dir": str(out_dir),
            "eval_xlsx": str(xlsx),
            "eval_exists": bool(xlsx.is_file()),
            "nll": record.get("nll", ""),
            "epoch": record.get("epoch", ""),
            "updates": exp.get("updates", ""),
        }
        if xlsx.is_file():
            summary = pd.read_excel(xlsx, sheet_name="summary")
            if not summary.empty:
                s = summary.iloc[0]
                tq = first_float(s, "TQ_mean", "TQ")
                dtq = first_float(s, "DTQ")
                ttq = first_float(s, "TTQ")
                row.update(
                    {
                        "TQ_mean": tq,
                        "DTQ": dtq,
                        "TTQ": ttq,
                        "score_TQ_DTQ_TTQ": tq + dtq + ttq,
                    }
                )
        rows.append(row)

    df = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"[Saved] {output}")


if __name__ == "__main__":
    main()
