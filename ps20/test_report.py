"""Build the frozen EVAL comparison after all test inference is complete."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .common import read_json, save_json
from .evaluate import EDGE_NAMES
from .pilot_report import (
    aggregate,
    attention_analysis,
    dynamic_analysis,
    paired_bootstrap,
)


def build(output, data, config):
    seeds = [int(seed) for seed in config["training"]["seeds"]]
    aggregate_rows = aggregate(
        output,
        config,
        summary_name="test_summary.json",
        frozen_name="frozen_dev.json",
    )
    save_json(output / "test_aggregate_metrics.json", aggregate_rows)
    bootstrap = paired_bootstrap(output, seeds, prefix="test_")
    save_json(output / "test_paired_bootstrap_event_f1.json", bootstrap)
    dynamic = {
        seed: dynamic_analysis(
            output, data, seed, split="eval", file_prefix="test_"
        )
        for seed in seeds
    }
    attention = {
        seed: attention_analysis(
            output, data, seed, split="eval", file_prefix="test_"
        )
        for seed in seeds
    }
    save_json(output / "test_dynamic_weight_summary.json", dynamic)
    save_json(output / "test_cross_attention_summary.json", attention)

    with (output / "test_results_by_seed.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        fields = [
            "method",
            "seed",
            "best_epoch",
            "dev_threshold",
            "test_event_f1",
            "test_precision",
            "test_recall",
            "test_frame_f1",
            "test_real_fpr",
            "fully_genuine_false_alarm",
            "unmatched_fp_events",
            *EDGE_NAMES,
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        summary = read_json(output / "test_summary.json")
        frozen = read_json(output / "frozen_dev.json")["records"]
        for method in ("A", "B"):
            for seed in seeds:
                name = f"{method}_{seed}"
                row = summary[name]
                writer.writerow(
                    {
                        "method": method,
                        "seed": seed,
                        "best_epoch": frozen[name]["epoch"],
                        "dev_threshold": frozen[name]["threshold"],
                        "test_event_f1": row["event_f1_iou05_percent"],
                        "test_precision": row["event_precision_percent"],
                        "test_recall": row["event_recall_percent"],
                        "test_frame_f1": row["frame_f1_percent"],
                        "test_real_fpr": row["real_duration_fpr_percent"],
                        "fully_genuine_false_alarm": row["fully_genuine"][
                            "false_alarm_recording_rate_percent"
                        ],
                        "unmatched_fp_events": row["overall"]["unmatched_fp_events"],
                        **{
                            name: row["event_bins"][name]["recall_percent"]
                            for name in EDGE_NAMES
                        },
                    }
                )

    delta = (
        aggregate_rows["A"]["event_f1"]["mean"]
        - aggregate_rows["B"]["event_f1"]["mean"]
    )
    deltas = np.asarray(aggregate_rows["A"]["event_f1"]["values"]) - np.asarray(
        aggregate_rows["B"]["event_f1"]["values"]
    )
    intervals = [
        bootstrap[str(seed)]["percentile_95_ci"] for seed in seeds
    ]
    clear = (
        abs(delta) >= 0.25
        and (np.all(deltas > 0) or np.all(deltas < 0))
        and all(interval[0] > 0 or interval[1] < 0 for interval in intervals)
    )
    if clear and delta > 0:
        conclusion = "冻结 EVAL 上方案 A 的平均 Event-F1 更高，且多个种子的区间支持该方向。"
    elif clear and delta < 0:
        conclusion = "冻结 EVAL 上方案 B 的平均 Event-F1 更高，且多个种子的区间支持该方向。"
    else:
        conclusion = (
            "冻结 EVAL 上两方案差异较小或区间跨 0，仍不足以认定明确胜者；"
            "应结合稳定性、短片段、误报和计算成本选择。"
        )
    lines = [
        "# PS 全量冻结 EVAL：动态尺度加权 vs Cross-Attention",
        "",
        "> 所有 epoch 和阈值在打开 EVAL 前已经由 DEV 固定；本报告没有重新选模型或校准阈值。",
        "",
        "## 数据",
        "",
        f"- EVAL 录音：{read_json(data / 'sample_audit.json')['recordings']}",
        "- 20ms 标签为唯一评价基准；40/80/160ms 不参与最终标签定义。",
        "- A/B 使用完全相同的 EVAL UID。",
        "",
        "## 主结果",
        "",
        "| 指标 | 方案 A | 方案 B |",
        "|---|---:|---:|",
        f"| Event-F1 | {aggregate_rows['A']['event_f1']['mean']:.4f} | {aggregate_rows['B']['event_f1']['mean']:.4f} |",
        f"| Event Precision | {aggregate_rows['A']['precision']['mean']:.4f} | {aggregate_rows['B']['precision']['mean']:.4f} |",
        f"| Event Recall | {aggregate_rows['A']['recall']['mean']:.4f} | {aggregate_rows['B']['recall']['mean']:.4f} |",
        f"| 0–40ms Recall | {aggregate_rows['A']['event_bins']['0_40ms']['recall']['mean']:.4f} | {aggregate_rows['B']['event_bins']['0_40ms']['recall']['mean']:.4f} |",
        f"| 40–80ms Recall | {aggregate_rows['A']['event_bins']['40_80ms']['recall']['mean']:.4f} | {aggregate_rows['B']['event_bins']['40_80ms']['recall']['mean']:.4f} |",
        f"| 80–160ms Recall | {aggregate_rows['A']['event_bins']['80_160ms']['recall']['mean']:.4f} | {aggregate_rows['B']['event_bins']['80_160ms']['recall']['mean']:.4f} |",
        f"| Frame F1 | {aggregate_rows['A']['frame_f1']['mean']:.4f} | {aggregate_rows['B']['frame_f1']['mean']:.4f} |",
        f"| Real-duration FPR | {aggregate_rows['A']['real_fpr']['mean']:.4f} | {aggregate_rows['B']['real_fpr']['mean']:.4f} |",
        f"| Fully genuine false alarm | {aggregate_rows['A']['fully_genuine_false_alarm']['mean']:.4f} | {aggregate_rows['B']['fully_genuine_false_alarm']['mean']:.4f} |",
        f"| Unmatched FP events | {aggregate_rows['A']['unmatched_fp_events']['mean']:.2f} | {aggregate_rows['B']['unmatched_fp_events']['mean']:.2f} |",
        f"| 参数量 | {aggregate_rows['A']['parameters']:,} | {aggregate_rows['B']['parameters']:,} |",
        f"| 单录音推理 ms | {aggregate_rows['A']['inference_ms']['mean']:.3f} | {aggregate_rows['B']['inference_ms']['mean']:.3f} |",
        "",
        "## 七档伪造时长召回",
        "",
        "| 区间 | EVAL 真事件数 | A | B |",
        "|---|---:|---:|---:|",
        *[
            f"| {name} | {aggregate_rows['A']['event_bins'][name]['truth']['mean']:.0f} | "
            f"{aggregate_rows['A']['event_bins'][name]['recall']['mean']:.4f} | "
            f"{aggregate_rows['B']['event_bins'][name]['recall']['mean']:.4f} |"
            for name in EDGE_NAMES
        ],
        "",
        "## 结论",
        "",
        f"- 多种子平均 Event-F1 差值 A−B：{delta:+.4f} 个百分点。",
        f"- A/B 种子标准差：{aggregate_rows['A']['event_f1']['sample_sd']:.4f} / "
        f"{aggregate_rows['B']['event_f1']['sample_sd']:.4f}。",
        *[
            f"- Seed {seed} 录音配对 bootstrap 95% 区间："
            f"[{interval[0]:+.4f}, {interval[1]:+.4f}] 个百分点。"
            for seed, interval in zip(seeds, intervals)
        ],
        f"- {conclusion}",
        "",
        "逐种子结果见 `test_results_by_seed.csv`；动态尺度权重和 Cross-Attention 图位于各运行目录。",
    ]
    (output / "TEST_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return aggregate_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build(
        args.output.resolve(),
        args.data.resolve(),
        read_json(args.config.resolve()),
    )


if __name__ == "__main__":
    main()

