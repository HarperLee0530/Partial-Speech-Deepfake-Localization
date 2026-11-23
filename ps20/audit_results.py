"""Independent consistency audit after frozen EVAL and report generation."""
from __future__ import annotations

import argparse
from pathlib import Path

from .common import code_hashes, read_json, save_json, sha256


def _required(path):
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    return Path(path)


def audit(args):
    config = read_json(args.config)
    data_audit = read_json(args.data / "audit.json")
    cache_audit = read_json(args.cache / "audit.json")
    frozen = read_json(args.output / "frozen.json")
    eval_open = read_json(args.output / "eval_open.json")
    checks = {}

    checks["data_audit_passed"] = data_audit.get("passed") is True
    expected_splits = {"train": 6345, "dev": 2484, "eval": 3562}
    checks["split_counts"] = {
        split: data_audit["splits"][split]["recordings"]
        for split in expected_splits
    }
    checks["split_counts_ok"] = checks["split_counts"] == expected_splits
    checks["no_lps_or_review"] = (
        data_audit.get("uses_lps") is False
        and data_audit.get("uses_train_review") is False
    )
    checks["coarse_derived_from_20ms"] = all(
        row["legacy_160_mismatches"] == 0
        for row in data_audit["splits"].values()
    )
    checks["cache_splits"] = sorted(cache_audit["splits"])
    checks["cache_splits_ok"] = checks["cache_splits"] == ["dev", "eval", "train"]
    checks["eval_gate_matches_frozen"] = (
        cache_audit.get("frozen_plan", {}).get("sha256") == sha256(args.output / "frozen.json")
    )
    checks["eval_open_after_freeze"] = eval_open.get(
        "evaluation_started_after_freeze"
    ) is True
    checks["eval_open_plan_matches"] = (
        eval_open.get("frozen_plan_sha256") == sha256(args.output / "frozen.json")
    )

    expected = {
        f"{arm}_{seed}"
        for arm in config["training"]["arms"]
        for seed in config["training"]["seeds"]
    }
    checks["frozen_runs"] = sorted(frozen["records"])
    checks["all_runs_frozen"] = set(frozen["records"]) == expected
    protocols = {}
    threshold_ok = True
    eval_metric_ok = True
    for name in sorted(expected):
        folder = args.output / name
        protocol = read_json(_required(folder / "protocol.json"))
        complete = read_json(_required(folder / "complete.json"))
        metrics = read_json(_required(folder / "eval_metrics.json"))
        checkpoint = _required(folder / "best.pt")
        if complete.get("eval_read") is not False:
            eval_metric_ok = False
        if complete.get("real_fpr_percent", 100) > 5 + 1e-10:
            threshold_ok = False
        if metrics["threshold"] != frozen["records"][name]["threshold"]:
            threshold_ok = False
        if sha256(checkpoint) != frozen["records"][name]["checkpoint_sha256"]:
            threshold_ok = False
        protocols[name] = {
            "train_uid_sha256": protocol["train_uid_sha256"],
            "dev_uid_sha256": protocol["dev_uid_sha256"],
            "train_cache_sha256": protocol["train_cache_sha256"],
            "dev_cache_sha256": protocol["dev_cache_sha256"],
            "losses": protocol["losses"],
            "eval_fields_present": any(
                key in protocol
                for key in ("eval_cache", "eval_ssl", "eval_manifest", "eval_labels20_sha256")
            ),
        }
    checks["all_thresholds_and_hashes_ok"] = threshold_ok
    checks["training_protocols_have_no_eval_data"] = all(
        not row["eval_fields_present"] for row in protocols.values()
    )
    checks["eval_metrics_consistent"] = eval_metric_ok
    checks["shared_train_protocol"] = len(
        {(row["train_uid_sha256"], row["train_cache_sha256"]) for row in protocols.values()}
    ) == 1
    checks["shared_dev_protocol"] = len(
        {(row["dev_uid_sha256"], row["dev_cache_sha256"]) for row in protocols.values()}
    ) == 1
    checks["source_sha256"] = {
        f"ps20/{name}": digest for name, digest in code_hashes().items()
    }

    key_files = [
        args.config,
        args.data / "audit.json",
        args.cache / "audit.json",
        args.output / "frozen.json",
        args.output / "eval_summary.json",
        args.output / "results_per_seed.csv",
        args.output / "results.csv",
        args.output / "FINAL_REPORT.md",
        *[args.output / name / "best.pt" for name in sorted(expected)],
    ]
    checks["artifact_sha256"] = {
        str(path.relative_to(args.output.parent)): sha256(_required(path))
        for path in key_files
    }
    checks["passed"] = all(
        value
        for key, value in checks.items()
        if key.endswith("_ok")
        or key in {
            "data_audit_passed",
            "no_lps_or_review",
            "coarse_derived_from_20ms",
            "eval_gate_matches_frozen",
            "eval_open_after_freeze",
            "eval_open_plan_matches",
            "all_runs_frozen",
            "all_thresholds_and_hashes_ok",
            "training_protocols_have_no_eval_data",
            "eval_metrics_consistent",
            "shared_train_protocol",
            "shared_dev_protocol",
        }
    )
    save_json(args.output / "AUDIT.json", checks)
    lines = [
        "# 实验独立审计",
        "",
        f"总体判定：{'PASS' if checks['passed'] else 'FAIL'}",
        "",
        f"- 数据划分：{checks['split_counts']}",
        f"- 160 ms 辅助标签由 20 ms 派生：{checks['coarse_derived_from_20ms']}",
        f"- 全部 15 个冻结运行存在：{checks['all_runs_frozen']}",
        f"- DEV 阈值与冻结权重哈希一致：{checks['all_thresholds_and_hashes_ok']}",
        f"- 训练协议未含 EVAL 数据：{checks['training_protocols_have_no_eval_data']}",
        f"- EVAL 在冻结计划之后打开：{checks['eval_open_after_freeze']}",
        f"- 训练数据协议跨实验一致：{checks['shared_train_protocol']}",
        f"- 开发数据协议跨实验一致：{checks['shared_dev_protocol']}",
        "",
        "完整哈希、划分计数和逐项检查保存在 `AUDIT.json`。",
    ]
    (args.output / "AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    args.output, args.data, args.cache, args.config = map(
        Path, (args.output.resolve(), args.data.resolve(), args.cache.resolve(), args.config.resolve())
    )
    result = audit(args)
    print({"passed": result["passed"]})


if __name__ == "__main__":
    main()

