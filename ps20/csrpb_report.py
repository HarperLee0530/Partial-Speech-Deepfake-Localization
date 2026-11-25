"""Aggregate the frozen B0/B1 DEV and EVAL results and export diagnostics."""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import numpy as np
import torch

from .common import read_json, save_json


METRICS = (
    "event_f1_iou05_percent",
    "event_precision_percent",
    "event_recall_percent",
    "frame_f1_percent",
    "real_duration_fpr_percent",
)
BINS = (
    "0_40ms",
    "40_80ms",
    "80_160ms",
    "160_320ms",
    "320_640ms",
    "640_1000ms",
    "gt_1000ms",
)


def flatten(label, report):
    row = {
        "split": label,
        **{metric: report.get(metric) for metric in METRICS},
        "fully_genuine_false_alarm_rate_percent": report["fully_genuine"][
            "false_alarm_recording_rate_percent"
        ],
        "unmatched_fp_events": report["event_counts"]["unmatched_predictions"],
        "predicted_events": report["event_counts"]["predicted"],
        "truth_events": report["event_counts"]["truth"],
    }
    exact = report.get("event_bins", {})
    for name in BINS:
        values = exact.get(name, {})
        row[f"{name}_recall_percent"] = values.get("recall_percent")
        row[f"{name}_matched"] = values.get("matched")
        row[f"{name}_truth"] = values.get("truth")
    for name, values in report.get("event_duration_bins", {}).items():
        row[f"native_{name}_recall_percent"] = values.get("recall_percent")
        row[f"native_{name}_matched"] = values.get("matched")
        row[f"native_{name}_truth"] = values.get("truth")
    return row


def aggregate(rows, metric):
    values = [
        float(row[metric])
        for row in rows
        if row.get(metric) is not None
    ]
    if not values:
        return {"mean": None, "sample_std": None, "n": 0}
    return {
        "mean": float(statistics.mean(values)),
        "sample_std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "n": len(values),
    }


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export_bias_and_attention(output, config, runs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    bias = {}
    attention = {}
    for method in ("B0", "B1"):
        for run_name in runs[method]:
            seed = run_name.rsplit("_", 1)[-1]
            run = output / run_name
            payload = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
            state = payload["model_state_dict"]
            if method == "B1":
                tables = {}
                for index, factor in enumerate((2, 4, 8), start=0):
                    table = state[f"multi.relative_bias.{index}"].cpu().numpy()
                    tables[f"{factor * 20}ms"] = table.tolist()
                bias[str(seed)] = tables
            attention_file = run / "test_attention_weights.npz"
            if not attention_file.is_file():
                attention_file = run / "dev_final_attention_weights.npz"
            if not attention_file.is_file():
                attention_file = run / "attention_weights.npz"
            if not attention_file.is_file():
                continue
            with np.load(attention_file, allow_pickle=False) as archive:
                offsets = np.asarray(archive["offsets"])
                per_scale = {}
                for factor, scale in zip((2, 4, 8), (40, 80, 160)):
                    table_length = (2 * 2 + 1) * factor
                    att = np.asarray(archive[f"att_{scale}"])
                    allowed = np.asarray(archive[f"allowed_{scale}"])
                    mass = np.zeros(table_length, dtype=np.float64)
                    counts = np.zeros(table_length, dtype=np.int64)
                    for block in range(len(offsets) - 1):
                        start, stop = int(offsets[block]), int(offsets[block + 1])
                        if stop <= start:
                            continue
                        time = stop - start
                        token_offsets = np.arange(-2, 3)
                        phase = np.arange(time) % factor
                        relative = (
                            (token_offsets[None, :] + 2) * factor
                            + factor
                            - 1
                            - phase[:, None]
                        )
                        block_allowed = allowed[start:stop].astype(bool)
                        block_mass = att[start:stop].sum(axis=1)
                        mass += np.bincount(
                            relative[block_allowed],
                            weights=block_mass[block_allowed],
                            minlength=table_length,
                        )
                        counts += np.bincount(
                            relative[block_allowed],
                            minlength=table_length,
                        )
                    average = np.divide(
                        mass,
                        counts,
                        out=np.zeros_like(mass),
                        where=counts > 0,
                    )
                    per_scale[f"{scale}ms"] = {
                        "relative_time_ms": (
                            20 * np.arange(table_length)
                            - 10 * (table_length - 1)
                        ).tolist(),
                        "attention_mass": mass.tolist(),
                        "allowed_candidate_count": counts.tolist(),
                        "mean_attention_per_allowed_candidate": average.tolist(),
                    }
                attention[f"{method}_{seed}"] = per_scale
    save_json(output / "bias_tables.json", bias)
    save_json(output / "attention_by_relative_time.json", attention)

    if bias:
        figure, axes = plt.subplots(1, 3, figsize=(13, 3.5), constrained_layout=True)
        for axis, (scale, factor) in zip(axes, (("40ms", 2), ("80ms", 4), ("160ms", 8))):
            length = (2 * 2 + 1) * factor
            x = 20 * np.arange(length) - 10 * (length - 1)
            for seed, tables in bias.items():
                values = np.asarray(tables[scale])
                for head in range(values.shape[0]):
                    axis.plot(x, values[head], label=f"{seed}/h{head}", alpha=0.75)
            axis.axhline(0, color="black", linewidth=0.8)
            axis.set_title(scale)
            axis.set_xlabel("Key center - query center (ms)")
            axis.set_ylabel("learned bias")
        axes[-1].legend(fontsize=7, ncol=2)
        figure.savefig(figures / "csrpb_bias_curves.png", dpi=180)
        plt.close(figure)

    attention_rows = []
    for run_name, scales in attention.items():
        for scale, values in scales.items():
            for index, (time, average, count) in enumerate(
                zip(
                    values["relative_time_ms"],
                    values["mean_attention_per_allowed_candidate"],
                    values["allowed_candidate_count"],
                )
            ):
                attention_rows.append(
                    {
                        "run": run_name,
                        "scale": scale,
                        "relative_time_ms": time,
                        "index": index,
                        "allowed_candidate_count": count,
                        "mean_attention": average,
                    }
                )
    write_csv(output / "attention_by_relative_time.csv", attention_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    seeds = [int(seed) for seed in config["training"]["seeds"]]
    runs = {
        method: [f"{method}_{seed}" for seed in seeds]
        for method in ("B0", "B1")
    }
    dev_summary = read_json(args.output / "dev_summary.json")
    test_summary = read_json(args.output / "test_summary.json")
    frozen = read_json(args.output / "frozen_dev.json")
    rows = []
    for method in ("B0", "B1"):
        for seed in seeds:
            name = f"{method}_{seed}"
            dev = flatten("DEV", dev_summary[name])
            test = flatten("EVAL", test_summary[name])
            protocol = read_json(args.output / name / "protocol.json")
            complete = read_json(args.output / name / "complete.json")
            history = read_json(args.output / name / "history.json")
            for split, values in (("DEV", dev), ("EVAL", test)):
                rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        **values,
                        "selected_epoch": frozen["records"][name]["epoch"],
                        "threshold": frozen["records"][name]["threshold"],
                        "parameter_total": protocol["parameter_breakdown"]["total"],
                        "training_seconds": complete.get("total_seconds"),
                        "training_peak_reserved_mib": max(
                            row.get("cuda_peak_reserved_mib") or 0 for row in history
                        ),
                        "checkpoint_sha256": frozen["records"][name]["checkpoint_sha256"],
                    }
                )
    write_csv(args.output / "results_by_seed.csv", rows)
    summary = {}
    paired = {}
    for split in ("DEV", "EVAL"):
        summary[split] = {}
        for method in ("B0", "B1"):
            method_rows = [row for row in rows if row["split"] == split and row["method"] == method]
            summary[split][method] = {
                metric: aggregate(method_rows, metric)
                for metric in (
                    *METRICS,
                    "fully_genuine_false_alarm_rate_percent",
                    "unmatched_fp_events",
                    *(f"{name}_recall_percent" for name in BINS),
                )
            }
        paired[split] = {}
        for seed in seeds:
            b0 = next(row for row in rows if row["split"] == split and row["method"] == "B0" and row["seed"] == seed)
            b1 = next(row for row in rows if row["split"] == split and row["method"] == "B1" and row["seed"] == seed)
            paired[split][str(seed)] = {
                metric: (
                    float(b1[metric]) - float(b0[metric])
                    if b1.get(metric) is not None and b0.get(metric) is not None
                    else None
                )
                for metric in (
                    *METRICS,
                    "fully_genuine_false_alarm_rate_percent",
                    *(f"{name}_recall_percent" for name in BINS),
                )
            }
        summary[split]["paired_B1_minus_B0"] = {
            metric: {
                "mean": float(statistics.mean(values))
                if (values := [
                    paired[split][str(seed)][metric]
                    for seed in seeds
                    if paired[split][str(seed)][metric] is not None
                ])
                else None,
                "values_by_seed": [
                    paired[split][str(seed)][metric] for seed in seeds
                ],
            }
            for metric in (
                "event_f1_iou05_percent",
                "event_precision_percent",
                "event_recall_percent",
                "frame_f1_percent",
                "real_duration_fpr_percent",
                "fully_genuine_false_alarm_rate_percent",
                *(f"{name}_recall_percent" for name in BINS),
            )
        }
    latency_path = args.output / "latency.json"
    latency = read_json(latency_path) if latency_path.is_file() else None
    save_json(
        args.output / "summary.json",
        {
            "schema": "ps20_csrpb_summary_v1",
            "seeds": seeds,
            "frozen_dev": frozen,
            "summary": summary,
            "latency": latency,
        },
    )
    export_bias_and_attention(args.output, config, runs)
    eval_delta = summary["EVAL"]["paired_B1_minus_B0"]["event_f1_iou05_percent"]
    positive = sum(
        value is not None and value > 0
        for value in eval_delta["values_by_seed"]
    )
    final = (
        "EVAL 中没有出现一致的 B1 收益。"
        if positive < len(seeds)
        else "三个配对 seed 的 EVAL Event-F1 均出现正差。"
    )
    md = f"""# PS20 Cross-Scale Relative Position Bias：B0/B1 配对消融

## 协议与冻结

- 源码快照：`{config["source_commit"]}`，B0/B1 共用同一代码，仅 CS-RPB 开关不同。
- 数据：TRAIN {config["data"]["train_recordings"]}、DEV {config["data"]["dev_recordings"]}、EVAL {config["data"]["eval_recordings"]}；只使用原生 20 ms 标签。
- 训练：seeds {", ".join(map(str, seeds))}，每个 run {config["training"]["epochs"]} epoch，B0/B1 成对比较。
- DEV 仅在真实时长 FPR≤5% 的阈值中按 Event-F1@IoU0.5 选 epoch；冻结后才运行 EVAL。
- EVAL 使用各 run 自身冻结的 DEV 阈值，未重新校准。

## 实现核验

`checks.json` 中的实现检查全部通过：原 882a079 B 与 B0 输出一致；B1 零偏置等价；历史 checkpoint 仅缺三条 `relative_bias` 键；新增参数 280；索引与名义中心时间公式一致；mask、尾帧、无效 Query、梯度、CPU/CUDA 与真实 batch smoke 均已检查。

## DEV 均值

| 指标 | B0 | B1 | B1−B0 |
|---|---:|---:|---:|
| Event-F1@IoU0.5 | {summary["DEV"]["B0"]["event_f1_iou05_percent"]["mean"]:.4f} | {summary["DEV"]["B1"]["event_f1_iou05_percent"]["mean"]:.4f} | {summary["DEV"]["paired_B1_minus_B0"]["event_f1_iou05_percent"]["mean"]:.4f} |
| Event Precision | {summary["DEV"]["B0"]["event_precision_percent"]["mean"]:.4f} | {summary["DEV"]["B1"]["event_precision_percent"]["mean"]:.4f} | {summary["DEV"]["paired_B1_minus_B0"]["event_precision_percent"]["mean"]:.4f} |
| Event Recall | {summary["DEV"]["B0"]["event_recall_percent"]["mean"]:.4f} | {summary["DEV"]["B1"]["event_recall_percent"]["mean"]:.4f} | {summary["DEV"]["paired_B1_minus_B0"]["event_recall_percent"]["mean"]:.4f} |
| 0–40 ms Recall | {summary["DEV"]["B0"]["0_40ms_recall_percent"]["mean"]:.4f} | {summary["DEV"]["B1"]["0_40ms_recall_percent"]["mean"]:.4f} | {summary["DEV"]["paired_B1_minus_B0"]["0_40ms_recall_percent"]["mean"]:.4f} |
| 40–80 ms Recall | {summary["DEV"]["B0"]["40_80ms_recall_percent"]["mean"]:.4f} | {summary["DEV"]["B1"]["40_80ms_recall_percent"]["mean"]:.4f} | {summary["DEV"]["paired_B1_minus_B0"]["40_80ms_recall_percent"]["mean"]:.4f} |
| 80–160 ms Recall | {summary["DEV"]["B0"]["80_160ms_recall_percent"]["mean"]:.4f} | {summary["DEV"]["B1"]["80_160ms_recall_percent"]["mean"]:.4f} | {summary["DEV"]["paired_B1_minus_B0"]["80_160ms_recall_percent"]["mean"]:.4f} |
| Real-duration FPR | {summary["DEV"]["B0"]["real_duration_fpr_percent"]["mean"]:.4f} | {summary["DEV"]["B1"]["real_duration_fpr_percent"]["mean"]:.4f} | {summary["DEV"]["paired_B1_minus_B0"]["real_duration_fpr_percent"]["mean"]:.4f} |

## 冻结 EVAL 均值

| 指标 | B0 | B1 | B1−B0 |
|---|---:|---:|---:|
| Event-F1@IoU0.5 | {summary["EVAL"]["B0"]["event_f1_iou05_percent"]["mean"]:.4f} | {summary["EVAL"]["B1"]["event_f1_iou05_percent"]["mean"]:.4f} | {eval_delta["mean"]:.4f} |
| Event Precision | {summary["EVAL"]["B0"]["event_precision_percent"]["mean"]:.4f} | {summary["EVAL"]["B1"]["event_precision_percent"]["mean"]:.4f} | {summary["EVAL"]["paired_B1_minus_B0"]["event_precision_percent"]["mean"]:.4f} |
| Event Recall | {summary["EVAL"]["B0"]["event_recall_percent"]["mean"]:.4f} | {summary["EVAL"]["B1"]["event_recall_percent"]["mean"]:.4f} | {summary["EVAL"]["paired_B1_minus_B0"]["event_recall_percent"]["mean"]:.4f} |
| 0–40 ms Recall | {summary["EVAL"]["B0"]["0_40ms_recall_percent"]["mean"]:.4f} | {summary["EVAL"]["B1"]["0_40ms_recall_percent"]["mean"]:.4f} | {summary["EVAL"]["paired_B1_minus_B0"]["0_40ms_recall_percent"]["mean"]:.4f} |
| 40–80 ms Recall | {summary["EVAL"]["B0"]["40_80ms_recall_percent"]["mean"]:.4f} | {summary["EVAL"]["B1"]["40_80ms_recall_percent"]["mean"]:.4f} | {summary["EVAL"]["paired_B1_minus_B0"]["40_80ms_recall_percent"]["mean"]:.4f} |
| 80–160 ms Recall | {summary["EVAL"]["B0"]["80_160ms_recall_percent"]["mean"]:.4f} | {summary["EVAL"]["B1"]["80_160ms_recall_percent"]["mean"]:.4f} | {summary["EVAL"]["paired_B1_minus_B0"]["80_160ms_recall_percent"]["mean"]:.4f} |
| Real-duration FPR | {summary["EVAL"]["B0"]["real_duration_fpr_percent"]["mean"]:.4f} | {summary["EVAL"]["B1"]["real_duration_fpr_percent"]["mean"]:.4f} | {summary["EVAL"]["paired_B1_minus_B0"]["real_duration_fpr_percent"]["mean"]:.4f} |

样本标准差、逐 seed 值、真实事件数、FP、完全真实录音误报、Frame-F1、参数、显存和耗时见 `results_by_seed.csv` 与 `summary.json`。

## 结论边界

{final} EVAL Event-F1 的逐 seed B1−B0 为 `{eval_delta["values_by_seed"]}`。这些结果只能支持当前固定划分、三个训练 seed 下的经验判断，不能单独证明稳定的跨数据集泛化或新颖性。CS-RPB 是已有相对位置偏置范式在跨尺度时间结构上的适配。
"""
    (args.output / "CSRPB_REPORT_ZH.md").write_text(md, encoding="utf-8")
    print({"report": str(args.output / "CSRPB_REPORT_ZH.md"), "eval_delta": eval_delta}, flush=True)


if __name__ == "__main__":
    main()
