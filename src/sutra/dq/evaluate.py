"""Measure the DQ agent against the injected ground truth (precision / recall / F1 per issue type)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def evaluate(issue_log: pd.DataFrame, ground_truth_path: Path) -> pd.DataFrame:
    """Per-issue-type precision/recall against ``dq_ground_truth.json``.

    Issue types the agent flags that were never injected (e.g. statistical outliers) are reported
    with ``injected = 0``: every such flag counts as a false positive in the overall precision.
    """
    gt = json.loads(Path(ground_truth_path).read_text())
    truth: dict[str, set[str]] = {}
    for table in gt["tables"].values():
        for issue, v in table["issues"].items():
            truth[issue] = set(v["keys"])
    pred = (
        issue_log.groupby("issue_type")["record_key"].apply(lambda s: set(s.astype(str))).to_dict()
    )

    rows: list[dict[str, Any]] = []
    for issue in sorted(set(truth) | set(pred)):
        t, p = truth.get(issue, set()), pred.get(issue, set())
        tp = len(t & p)
        precision = tp / len(p) if p else (1.0 if not t else 0.0)
        recall = tp / len(t) if t else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if recall and (precision + recall)
            else None
        )
        rows.append(
            {
                "issue_type": issue,
                "injected": len(t),
                "flagged": len(p),
                "true_positives": tp,
                "precision": round(precision, 4),
                "recall": None if recall is None else round(recall, 4),
                "f1": None if f1 is None else round(f1, 4),
            }
        )
    df = pd.DataFrame(rows)
    tp, flagged, injected = df["true_positives"].sum(), df["flagged"].sum(), df["injected"].sum()
    micro_p = tp / flagged if flagged else 0.0
    micro_r = tp / injected if injected else 0.0
    overall = {
        "issue_type": "OVERALL (micro)",
        "injected": int(injected),
        "flagged": int(flagged),
        "true_positives": int(tp),
        "precision": round(micro_p, 4),
        "recall": round(micro_r, 4),
        "f1": round(2 * micro_p * micro_r / (micro_p + micro_r), 4) if micro_p + micro_r else 0.0,
    }
    return pd.concat([df, pd.DataFrame([overall])], ignore_index=True)
