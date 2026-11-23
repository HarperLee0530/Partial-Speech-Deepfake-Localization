"""Aggregate the two pure 20ms-only feature baselines."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .common import read_json, save_json
from .evaluate import EDGE_NAMES


METHODS = ("M", "W0")


def mean_sd(values):
    array = np.asarray(values, dtype=np.float64)
    return {"mean": float(array.mean()),
            "sample_sd": float(array.std(ddof=1)) if len(array) > 1 else None,
            "values": array.tolist()}


def aggregate(summary, seeds):
    result = {}
    for method in METHODS:
        rows = [summary[f"{method}_{seed}"] for seed in seeds]
        result[method] = {
            "event_f1": mean_sd([r["event_f1_iou05_percent"] for r in rows]),
            "precision": mean_sd([r["event_precision_percent"] for r in rows]),
            "recall": mean_sd([r["event_recall_percent"] for r in rows]),
            "frame_f1": mean_sd([r["frame_f1_percent"] for r in rows]),
            "real_fpr": mean_sd([r["real_duration_fpr_percent"] for r in rows]),
            "fully_genuine": mean_sd([r["fully_genuine"]["false_alarm_recording_rate_percent"] for r in rows]),
            "unmatched_fp": mean_sd([r["overall"]["unmatched_fp_events"] for r in rows]),
            "parameters": rows[0]["parameter_breakdown"]["total"],
            "inference_ms": mean_sd([r["median_inference_ms"] for r in rows]),
            "training_seconds": mean_sd([r["training_seconds"] for r in rows]),
            "peak_mib": mean_sd([r["training_peak_reserved_mib"] for r in rows]),
            "event_bins": {
                name: mean_sd([r["event_bins"][name]["recall_percent"] for r in rows])
                for name in EDGE_NAMES
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    config = read_json(args.config.resolve())
    seeds = [int(seed) for seed in config["training"]["seeds"]]
    dev_summary = read_json(output / "dev_summary.json")
    test_summary = read_json(output / "test_summary.json")
    dev = aggregate(dev_summary, seeds)
    test = aggregate(test_summary, seeds)
    save_json(output / "baseline_dev_aggregate.json", dev)
    save_json(output / "baseline_test_aggregate.json", test)
    with (output / "results_by_seed.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["split", "method", "seed", "event_f1", "precision", "recall", "frame_f1",
                  "real_fpr", "fully_genuine_false_alarm", "unmatched_fp_events",
                  "parameters", "inference_ms", *EDGE_NAMES]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for split, summary in (("dev", dev_summary), ("test", test_summary)):
            for method in METHODS:
                for seed in seeds:
                    row = summary[f"{method}_{seed}"]
                    writer.writerow({
                        "split": split, "method": method, "seed": seed,
                        "event_f1": row["event_f1_iou05_percent"],
                        "precision": row["event_precision_percent"],
                        "recall": row["event_recall_percent"],
                        "frame_f1": row["frame_f1_percent"],
                        "real_fpr": row["real_duration_fpr_percent"],
                        "fully_genuine_false_alarm": row["fully_genuine"]["false_alarm_recording_rate_percent"],
                        "unmatched_fp_events": row["overall"]["unmatched_fp_events"],
                        "parameters": row["parameter_breakdown"]["total"],
                        "inference_ms": row["median_inference_ms"],
                        **{name: row["event_bins"][name]["recall_percent"] for name in EDGE_NAMES},
                    })

    def table(split_rows):
        return [
            f"| Event-F1 | {split_rows['M']['event_f1']['mean']:.4f} | {split_rows['W0']['event_f1']['mean']:.4f} |",
            f"| Precision | {split_rows['M']['precision']['mean']:.4f} | {split_rows['W0']['precision']['mean']:.4f} |",
            f"| Recall | {split_rows['M']['recall']['mean']:.4f} | {split_rows['W0']['recall']['mean']:.4f} |",
            f"| 0–40ms Recall | {split_rows['M']['event_bins']['0_40ms']['mean']:.4f} | {split_rows['W0']['event_bins']['0_40ms']['mean']:.4f} |",
            f"| 40–80ms Recall | {split_rows['M']['event_bins']['40_80ms']['mean']:.4f} | {split_rows['W0']['event_bins']['40_80ms']['mean']:.4f} |",
            f"| 80–160ms Recall | {split_rows['M']['event_bins']['80_160ms']['mean']:.4f} | {split_rows['W0']['event_bins']['80_160ms']['mean']:.4f} |",
            f"| Frame F1 | {split_rows['M']['frame_f1']['mean']:.4f} | {split_rows['W0']['frame_f1']['mean']:.4f} |",
            f"| Real-duration FPR | {split_rows['M']['real_fpr']['mean']:.4f} | {split_rows['W0']['real_fpr']['mean']:.4f} |",
            f"| Fully genuine false alarm | {split_rows['M']['fully_genuine']['mean']:.4f} | {split_rows['W0']['fully_genuine']['mean']:.4f} |",
            f"| Parameters | {split_rows['M']['parameters']:,} | {split_rows['W0']['parameters']:,} |",
            f"| Inference ms | {split_rows['M']['inference_ms']['mean']:.3f} | {split_rows['W0']['inference_ms']['mean']:.3f} |",
        ]
    lines = [
        "# PS 全量纯基线：LogMel 与 WavLM 全局共享权重",
        "",
        "> 两条基线均不包含 A/B 多尺度模块，训练只使用原生 20ms 主损失、Boundary 和 Consistency；没有 160ms 损失或旧标签。",
        "",
        "- `M`：LogMel → CNN-BiGRU → 20ms 输出",
        "- `W0`：WavLM 6/9/12 的全局共享 Softmax 层权重 → CNN-BiGRU → 20ms 输出",
        "",
        "## DEV",
        "",
        "| 指标 | M | W0 |",
        "|---|---:|---:|",
        *table(dev),
        "",
        "## 冻结 EVAL",
        "",
        "| 指标 | M | W0 |",
        "|---|---:|---:|",
        *table(test),
        "",
        "逐种子结果和七档时长召见见 `results_by_seed.csv`。",
    ]
    (output / "BASELINE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

