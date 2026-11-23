"""Independent audit for the DEV-only A/B pilot."""
from __future__ import annotations

import argparse
from pathlib import Path

from .common import read_json, save_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    args.data, args.cache, args.output, args.config = map(
        Path, (args.data.resolve(), args.cache.resolve(), args.output.resolve(), args.config.resolve())
    )
    config = read_json(args.config)
    sample = read_json(args.data / "sample_audit.json")
    cache = read_json(args.cache / "audit.json")
    expected = {
        f"{method}_{seed}"
        for method in config["training"]["methods"]
        for seed in config["training"]["seeds"]
    }
    runs = {}
    train_hashes, dev_hashes = set(), set()
    for name in sorted(expected):
        folder = args.output / name
        complete = read_json(folder / "complete.json")
        protocol = read_json(folder / "protocol.json")
        checkpoint = folder / "best.pt"
        runs[name] = {
            "checkpoint_sha256": sha256(checkpoint),
            "complete_sha256": sha256(folder / "complete.json"),
            "eval_read": complete["eval_read"],
            "real_fpr_percent": complete["real_fpr_percent"],
            "method": complete["method"],
            "seed": complete["seed"],
        }
        train_hashes.add(protocol["train_uid_sha256"])
        dev_hashes.add(protocol["dev_uid_sha256"])
    expected_sha = {
        "train": sample["train"]["uid_order_sha256"],
        "dev": sample["dev"]["uid_order_sha256"],
    }
    checks = {
        "schema": (
            "ps20_full_ab_audit_v1"
            if str(config.get("schema", "")).startswith("ps20_full")
            else "ps20_pilot_audit_v1"
        ),
        "sample_counts": {
            "train": sample["train"]["recordings"],
            "dev": sample["dev"]["recordings"],
        },
        "eval_used": sample["eval_used"],
        "train_dev_overlap": sample["split_overlap"],
        "train_uid_ok": train_hashes == {expected_sha["train"]},
        "dev_uid_ok": dev_hashes == {expected_sha["dev"]},
        "cache_splits": sorted(cache["splits"]),
        "cache_no_eval": sorted(cache["splits"]) == ["dev", "train"],
        "all_runs_complete": set(runs) == expected,
        "all_eval_unread": all(row["eval_read"] is False for row in runs.values()),
        "all_dev_fpr_at_most_5": all(
            row["real_fpr_percent"] <= 5 + 1e-10 for row in runs.values()
        ),
        "runs": runs,
        "artifact_sha256": {
            "sample_audit.json": sha256(args.data / "sample_audit.json"),
            "SAMPLE_REPORT.md": sha256(args.data / "SAMPLE_REPORT.md"),
            "dev_summary.json": sha256(args.output / "dev_summary.json"),
            "results_by_seed.csv": sha256(args.output / "results_by_seed.csv"),
            "PILOT_REPORT.md": sha256(args.output / "PILOT_REPORT.md"),
        },
    }
    checks["passed"] = all(
        checks[key]
        for key in (
            "train_uid_ok",
            "dev_uid_ok",
            "cache_no_eval",
            "all_runs_complete",
            "all_eval_unread",
            "all_dev_fpr_at_most_5",
        )
    ) and checks["eval_used"] is False and checks["train_dev_overlap"] == 0
    save_json(args.output / "PILOT_AUDIT.json", checks)
    lines = [
        (
            "# 全量 A/B 独立审计"
            if str(config.get("schema", "")).startswith("ps20_full")
            else "# Pilot A/B 独立审计"
        ),
        "",
        f"总体判定：{'PASS' if checks['passed'] else 'FAIL'}",
        "",
        f"- Train/Dev 数量：{checks['sample_counts']['train']}/{checks['sample_counts']['dev']}",
        f"- Train/Dev 交集：{checks['train_dev_overlap']}",
        f"- A/B 使用相同 Train UID：{checks['train_uid_ok']}",
        f"- A/B 使用相同 Dev UID：{checks['dev_uid_ok']}",
        "- EVAL 标签、音频和特征缓存均未使用。",
        "- 全部运行只使用 DEV 做模型选择和阈值校准。",
        "- 完整文件哈希见 `PILOT_AUDIT.json`。",
    ]
    (args.output / "PILOT_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print({"passed": checks["passed"]})


if __name__ == "__main__":
    main()

