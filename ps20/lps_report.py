"""Summarize frozen PS-to-LPS B1 and B1+REBR evaluation."""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

from .common import read_json, save_json


BINS = ("0_40ms", "40_80ms", "80_160ms", "160_320ms", "320_640ms", "640_1000ms", "gt_1000ms")


def base_row(report):
    return {
        "event_f1": report["event_f1_iou05_percent"],
        "precision": report["event_precision_percent"],
        "recall": report["event_recall_percent"],
        "frame_f1": report["frame_f1_percent"],
        "real_fpr": report["real_duration_fpr_percent"],
        "genuine_alarm": report["fully_genuine"]["false_alarm_recording_rate_percent"],
        "unmatched_fp": report["event_counts"]["unmatched_predictions"],
        **{
            f"{name}_recall": report["event_bins"][name]["recall_percent"]
            for name in BINS
        },
        **{
            f"{name}_truth": report["event_bins"][name]["truth"]
            for name in BINS
        },
    }


def rebr_row(report):
    main = report["methods"]["R2"]["main_mask"]
    return {
        "event_f1": main["main_mask_event_f1_iou05"],
        "precision": main["event_precision_iou05"],
        "recall": main["event_recall_iou05"],
        "frame_f1": main["frame_f1"],
        "real_fpr": main["real_duration_fpr"],
        "genuine_alarm": main["fully_genuine_false_alarm_rate"],
        "unmatched_fp": main["unmatched_fp_per_hour"],
        **{
            f"{name}_recall": main["event_bins"][name]["recall"]
            for name in BINS
        },
        **{
            f"{name}_truth": main["event_bins"][name]["truth"]
            for name in BINS
        },
    }


def aggregate(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return {
        "mean": float(statistics.mean(values)) if values else None,
        "sample_std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "n": len(values),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-audit", type=Path, required=True)
    args = parser.parse_args()
    sample = read_json(args.sample_audit)
    rows = []
    for seed in (666, 667, 668):
        folder = args.output / f"B1_{seed}"
        b1 = base_row(read_json(folder / "b1_metrics.json"))
        rebr = rebr_row(read_json(folder / "rebr_metrics.json"))
        rows.append({"seed": seed, "method": "B1", **b1})
        rows.append({"seed": seed, "method": "B1+REBR", **rebr})
    fields = sorted({key for row in rows for key in row})
    with (args.output / "results_by_seed.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    metrics = (
        "event_f1",
        "precision",
        "recall",
        "frame_f1",
        "real_fpr",
        "genuine_alarm",
        "unmatched_fp",
        *(f"{name}_recall" for name in BINS),
    )
    summary = {}
    by_seed_delta = {}
    for method in ("B1", "B1+REBR"):
        subset = [row for row in rows if row["method"] == method]
        summary[method] = {metric: aggregate(subset, metric) for metric in metrics}
    for seed in (666, 667, 668):
        b1 = next(row for row in rows if row["seed"] == seed and row["method"] == "B1")
        rb = next(row for row in rows if row["seed"] == seed and row["method"] == "B1+REBR")
        by_seed_delta[str(seed)] = {
            metric: rb[metric] - b1[metric]
            for metric in metrics
            if rb[metric] is not None and b1[metric] is not None
        }
    result = {
        "schema": "ps20_lps_generalization_v1",
        "dataset": "LlamaPartialSpoof reduced 5%",
        "recordings": sample["recordings"],
        "mixtures": sample["mixture_counts"],
        "event_counts": sample["event_counts_by_native20_duration"],
        "uid_order_sha256": sample["uid_order_sha256"],
        "labels20_sha256": sample["labels20_sha256"],
        "selection": "PS DEV frozen checkpoints and thresholds; no LPS tuning",
        "summary": summary,
        "paired_B1_REBR_minus_B1": by_seed_delta,
        "rows": rows,
    }
    save_json(args.output / "summary.json", result)
    md = f"""# PS → LPS 跨数据集泛化结果

## 协议

- LPS：LlamaPartialSpoof reduced 5%，{sample["recordings"]} 条。
- 混合结构：{sample["mixture_counts"]}。
- 标签：原生 20 ms；已从官方 `1=real,0=fake` 转换为内部 `1=fake,0=real`。
- B1 和 B1+REBR 均使用 PS DEV 冻结的 checkpoint 与阈值。
- LPS 未参与训练、epoch 选择、阈值校准或 REBR 训练。
- LPS 与 PS Train/Dev/Eval 的 UID 交集均为 0。

## 三 seed 均值

| 指标 | B1 | B1+REBR |
|---|---:|---:|
| Event-F1@IoU0.5 | {summary["B1"]["event_f1"]["mean"]:.4f} | {summary["B1+REBR"]["event_f1"]["mean"]:.4f} |
| Event Precision | {summary["B1"]["precision"]["mean"]:.4f} | {summary["B1+REBR"]["precision"]["mean"]:.4f} |
| Event Recall | {summary["B1"]["recall"]["mean"]:.4f} | {summary["B1+REBR"]["recall"]["mean"]:.4f} |
| Frame F1 | {summary["B1"]["frame_f1"]["mean"]:.4f} | {summary["B1+REBR"]["frame_f1"]["mean"]:.4f} |
| Real-duration FPR | {summary["B1"]["real_fpr"]["mean"]:.4f} | {summary["B1+REBR"]["real_fpr"]["mean"]:.4f} |
| 0–40 ms Recall | {summary["B1"]["0_40ms_recall"]["mean"]:.4f} | {summary["B1+REBR"]["0_40ms_recall"]["mean"]:.4f} |
| 40–80 ms Recall | {summary["B1"]["40_80ms_recall"]["mean"]:.4f} | {summary["B1+REBR"]["40_80ms_recall"]["mean"]:.4f} |
| 80–160 ms Recall | {summary["B1"]["80_160ms_recall"]["mean"]:.4f} | {summary["B1+REBR"]["80_160ms_recall"]["mean"]:.4f} |

## 分时长召回

| GT 时长 | 真事件数 | B1 Recall | B1+REBR Recall |
|---|---:|---:|---:|
{chr(10).join(
    f'| {name} | {sample["event_counts_by_native20_duration"].get(name, 0)} | '
    f'{summary["B1"][name + "_recall"]["mean"]:.4f} | '
    f'{summary["B1+REBR"][name + "_recall"]["mean"]:.4f} |'
    for name in BINS
)}

逐 seed 数值、各时长真事件数和配对差值见 `results_by_seed.csv` 与 `summary.json`。

## 解释边界

这是冻结 PS 模型的跨数据集评测，不是重新训练。PS 与 LPS 的 UID 不相交，但目前没有
独立证明底层说话人和原始来源完全不相交，因此应表述为“跨数据集/跨编辑域泛化”，
而不是“完全未见说话人的泛化”。LPS 是正式保留测试集，不用于任何调参。
"""
    (args.output / "LPS_REPORT_ZH.md").write_text(md, encoding="utf-8")
    print({"summary": summary, "out": str(args.output)}, flush=True)


if __name__ == "__main__":
    main()
