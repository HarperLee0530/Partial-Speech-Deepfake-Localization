"""Audit that EVAL was opened only after all DEV selections were frozen."""
from __future__ import annotations

import argparse
from pathlib import Path

from .common import read_json, save_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = read_json(args.config.resolve())
    expected = {
        f"{method}_{seed}"
        for method in config["training"]["methods"]
        for seed in config["training"]["seeds"]
    }
    frozen = read_json(args.output / "frozen_dev.json")
    opened = read_json(args.output / "test_open.json")
    data = read_json(args.data / "sample_audit.json")
    cache = read_json(args.cache / "audit.json")
    runs = {}
    for name in sorted(expected):
        folder = args.output / name
        metrics = read_json(folder / "test_metrics.json")
        runs[name] = {
            "checkpoint_sha256": frozen["records"][name]["checkpoint_sha256"],
            "dev_threshold": frozen["records"][name]["threshold"],
            "test_threshold": metrics["threshold"],
            "test_metrics_sha256": sha256(folder / "test_metrics.json"),
        }
    checks = {
        "schema": "ps20_full_ab_test_audit_v1",
        "eval_recordings": data["recordings"],
        "expected_eval_recordings": 3562,
        "all_six_test_runs": set(runs) == expected,
        "frozen_before_eval": opened["schema"] == "ps20_test_open_v1",
        "frozen_plan_sha256": opened["frozen_dev_plan_sha256"],
        "current_frozen_plan_sha256": sha256(args.output / "frozen_dev.json"),
        "eval_verified_in_cache": (
            "eval" in cache["splits"]
            and cache["splits"]["eval"]["recordings"] == 3562
        ),
        "thresholds_equal_frozen_dev": all(
            row["dev_threshold"] == row["test_threshold"] for row in runs.values()
        ),
        "threshold_recalibration": opened["threshold_recalibration"],
        "model_selection_after_eval": opened["model_selection_after_eval"],
        "runs": runs,
        "report_sha256": sha256(args.output / "TEST_REPORT.md"),
        "csv_sha256": sha256(args.output / "test_results_by_seed.csv"),
    }
    checks["passed"] = all(
        [
            checks["eval_recordings"] == checks["expected_eval_recordings"],
            checks["all_six_test_runs"],
            checks["frozen_before_eval"],
            checks["frozen_plan_sha256"] == checks["current_frozen_plan_sha256"],
            checks["eval_verified_in_cache"],
            checks["thresholds_equal_frozen_dev"],
            checks["threshold_recalibration"] is False,
            checks["model_selection_after_eval"] is False,
        ]
    )
    save_json(args.output / "TEST_AUDIT.json", checks)
    lines = [
        "# 全量 EVAL 独立审计",
        "",
        f"总体判定：{'PASS' if checks['passed'] else 'FAIL'}",
        "",
        f"- EVAL 录音：{checks['eval_recordings']}",
        f"- 6 个冻结模型均有测试结果：{checks['all_six_test_runs']}",
        f"- 测试阈值等于冻结 DEV 阈值：{checks['thresholds_equal_frozen_dev']}",
        f"- 测试阶段重新调阈值：{checks['threshold_recalibration']}",
        f"- 测试后重新选模型：{checks['model_selection_after_eval']}",
        "",
        "完整哈希和逐模型阈值见 `TEST_AUDIT.json`。",
    ]
    (args.output / "TEST_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print({"passed": checks["passed"]})


if __name__ == "__main__":
    main()

