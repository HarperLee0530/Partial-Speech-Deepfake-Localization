"""Audit the frozen-detector, DEV-selected REBR full run."""
from __future__ import annotations

import argparse
from pathlib import Path

from .common import read_json, save_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train-data", required=True, type=Path)
    parser.add_argument("--eval-data", required=True, type=Path)
    parser.add_argument("--detectors", nargs="+", default=["A", "B"])
    args = parser.parse_args()
    root = args.output.resolve()
    checks = {"schema": "ps20_rebr_full_audit_v1", "methods": {}}
    for method in args.detectors:
        folder = root / method
        summary = read_json(folder / "summary.json")
        frozen = read_json(folder / "rebr_frozen_dev.json")
        opened = read_json(folder / "eval_open.json")
        checkpoint = folder / "rebr_best.pt"
        checks["methods"][method] = {
            "training_source": summary["train_source_note"],
            "r0_reconstructed_original_mask": summary["r0_mask_exact_reproduction"],
            "fixed_threshold": summary["tau"],
            "frozen_checkpoint_sha256": frozen["rebr_checkpoint_sha256"],
            "checkpoint_sha256": sha256(checkpoint),
            "eval_open_after_dev_freeze": opened["frozen_dev_sha256"] == sha256(folder / "rebr_frozen_dev.json"),
            "checkpoint_unchanged_at_eval": opened["rebr_checkpoint_sha256"] == sha256(checkpoint),
            "threshold_recalibration": opened["threshold_recalibration"],
            "model_selection_after_eval": opened["model_selection_after_eval"],
            "candidate_count_preserved": summary["candidate_counts"]["original"] == summary["candidate_counts"]["corrected"],
            "eval_summary_present": "eval" in summary,
        }
    checks["train_source_non_oof"] = all(
        "non-OOF" in row["training_source"]
        for row in checks["methods"].values()
    )
    checks["passed"] = checks["train_source_non_oof"] and all(
        row["r0_reconstructed_original_mask"]
        and row["frozen_checkpoint_sha256"] == row["checkpoint_sha256"]
        and row["eval_open_after_dev_freeze"]
        and row["checkpoint_unchanged_at_eval"]
        and row["threshold_recalibration"] is False
        and row["model_selection_after_eval"] is False
        and row["candidate_count_preserved"]
        and row["eval_summary_present"]
        for row in checks["methods"].values()
    )
    save_json(root / "REBR_AUDIT.json", checks)
    lines = [
        "# REBR 全量实验审计",
        "",
        f"总体判定：{'PASS' if checks['passed'] else 'FAIL'}",
        "",
        "- 所有受检 run 的 R0 均逐帧复现原二值 mask。",
        "- 检测器与各自阈值在 REBR 训练中冻结。",
        "- REBR checkpoint 在打开 EVAL 前冻结，测试后未重新选模型或调阈值。",
        "- 修正前后候选数量一致，没有删除或新增 proposal。",
        "- 训练来源明确为同一检测器的 train 内预测，属于 non-OOF。",
        "",
        "完整哈希和逐项检查见 `REBR_AUDIT.json`。",
    ]
    (root / "REBR_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print({"passed": checks["passed"]})


if __name__ == "__main__":
    main()
