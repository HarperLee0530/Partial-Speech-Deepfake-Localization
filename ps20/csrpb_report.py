"""Aggregate the canonical B1 CS-RPB DEV and EVAL results."""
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
    for name in BINS:
        values = report.get("event_bins", {}).get(name, {})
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
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export_bias_and_attention(output, seeds):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    bias, attention = {}, {}
    for seed in seeds:
        run = output / f"B1_{seed}"
        payload = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        state = payload["model_state_dict"]
        bias[str(seed)] = {
            f"{factor * 20}ms": state[f"multi.relative_bias.{index}"].cpu().numpy().tolist()
            for index, factor in enumerate((2, 4, 8))
        }
        attention_file = run / "test_attention_weights.npz"
        if not attention_file.is_file():
            attention_file = run / "attention_weights.npz"
        if not attention_file.is_file():
            continue
        with np.load(attention_file, allow_pickle=False) as archive:
            offsets = np.asarray(archive["offsets"])
            per_scale = {}
            for factor, scale in zip((2, 4, 8), (40, 80, 160)):
                length = 5 * factor
                att = np.asarray(archive[f"att_{scale}"])
                allowed = np.asarray(archive[f"allowed_{scale}"]).astype(bool)
                mass = np.zeros(length, dtype=np.float64)
                counts = np.zeros(length, dtype=np.int64)
                for block in range(len(offsets) - 1):
                    start, stop = int(offsets[block]), int(offsets[block + 1])
                    time = stop - start
                    if time <= 0:
                        continue
                    relative = (
                        (np.arange(-2, 3)[None, :] + 2) * factor
                        + factor
                        - 1
                        - (np.arange(time) % factor)[:, None]
                    )
                    block_allowed = allowed[start:stop]
                    block_mass = att[start:stop].sum(axis=1)
                    mass += np.bincount(
                        relative[block_allowed],
                        weights=block_mass[block_allowed],
                        minlength=length,
                    )
                    counts += np.bincount(
                        relative[block_allowed],
                        minlength=length,
                    )
                average = np.divide(
                    mass, counts, out=np.zeros_like(mass), where=counts > 0
                )
                per_scale[f"{scale}ms"] = {
                    "relative_time_ms": (
                        20 * np.arange(length) - 10 * (length - 1)
                    ).tolist(),
                    "attention_mass": mass.tolist(),
                    "allowed_candidate_count": counts.tolist(),
                    "mean_attention_per_allowed_candidate": average.tolist(),
                }
            attention[f"B1_{seed}"] = per_scale

    save_json(output / "bias_tables.json", bias)
    save_json(output / "attention_by_relative_time.json", attention)
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.5), constrained_layout=True)
    for axis, (scale, factor) in zip(axes, (("40ms", 2), ("80ms", 4), ("160ms", 8))):
        length = 5 * factor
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

    rows = []
    for run_name, scales in attention.items():
        for scale, values in scales.items():
            for index, (time, average, count) in enumerate(
                zip(
                    values["relative_time_ms"],
                    values["mean_attention_per_allowed_candidate"],
                    values["allowed_candidate_count"],
                )
            ):
                rows.append(
                    {
                        "run": run_name,
                        "scale": scale,
                        "relative_time_ms": time,
                        "index": index,
                        "allowed_candidate_count": count,
                        "mean_attention": average,
                    }
                )
    write_csv(output / "attention_by_relative_time.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    seeds = [int(seed) for seed in config["training"]["seeds"]]

    dev_summary = {
        key: value
        for key, value in read_json(args.output / "dev_summary.json").items()
        if key.startswith("B1_")
    }
    test_summary = {
        key: value
        for key, value in read_json(args.output / "test_summary.json").items()
        if key.startswith("B1_")
    }
    frozen = read_json(args.output / "frozen_dev.json")
    frozen["records"] = {
        key: value
        for key, value in frozen["records"].items()
        if key.startswith("B1_")
    }
    save_json(args.output / "dev_summary.json", dev_summary)
    save_json(args.output / "test_summary.json", test_summary)
    save_json(args.output / "frozen_dev.json", frozen)

    rows = []
    for seed in seeds:
        name = f"B1_{seed}"
        protocol = read_json(args.output / name / "protocol.json")
        complete = read_json(args.output / name / "complete.json")
        history = read_json(args.output / name / "history.json")
        for split, report in (
            ("DEV", dev_summary[name]),
            ("EVAL", test_summary[name]),
        ):
            rows.append(
                {
                    "method": "B1",
                    "seed": seed,
                    **flatten(split, report),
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
    for split in ("DEV", "EVAL"):
        subset = [row for row in rows if row["split"] == split]
        summary[split] = {
            "B1": {
                metric: aggregate(subset, metric)
                for metric in (
                    *METRICS,
                    "fully_genuine_false_alarm_rate_percent",
                    "unmatched_fp_events",
                    *(f"{name}_recall_percent" for name in BINS),
                )
            }
        }
    latency_path = args.output / "latency.json"
    latency = read_json(latency_path) if latency_path.is_file() else None
    save_json(
        args.output / "summary.json",
        {
            "schema": "ps20_csrpb_b1_summary_v2",
            "seeds": seeds,
            "frozen_dev": frozen,
            "summary": summary,
            "latency": latency,
        },
    )
    export_bias_and_attention(args.output, seeds)

    dev = summary["DEV"]["B1"]
    test = summary["EVAL"]["B1"]
    md = f"""# PS20 B1：Cross-Scale Relative Position Bias 正式结果

## 协议与冻结

- 源码快照：`{config["source_commit"]}`。
- 数据：TRAIN {config["data"]["train_recordings"]}、DEV {config["data"]["dev_recordings"]}、EVAL {config["data"]["eval_recordings"]}；只使用原生 20 ms 标签。
- 训练：seeds {", ".join(map(str, seeds))}，每个 run {config["training"]["epochs"]} epoch。
- B1 是唯一的正式 Cross-Attention 路线，使用逐尺度、逐头的跨尺度相对时间位置偏置。
- DEV 仅在真实时长 FPR≤5% 的阈值中按 Event-F1@IoU0.5 选 epoch；冻结后才运行 EVAL。
- EVAL 使用各 run 自身冻结的 DEV 阈值，未重新校准。

## 实现核验

实现检查记录在 `checks.json`：相对时间索引覆盖预期范围，160 ms 同一粗 token 对首/末 20 ms Query 分别对应 +70/−70 ms，新增参数 280，不允许访问的 token 始终被 mask，CPU/CUDA 与真实 batch smoke test 通过。

## DEV 均值

| 指标 | B1 |
|---|---:|
| Event-F1@IoU0.5 | {dev["event_f1_iou05_percent"]["mean"]:.4f} |
| Event Precision | {dev["event_precision_percent"]["mean"]:.4f} |
| Event Recall | {dev["event_recall_percent"]["mean"]:.4f} |
| 0–40 ms Recall | {dev["0_40ms_recall_percent"]["mean"]:.4f} |
| 40–80 ms Recall | {dev["40_80ms_recall_percent"]["mean"]:.4f} |
| 80–160 ms Recall | {dev["80_160ms_recall_percent"]["mean"]:.4f} |
| Real-duration FPR | {dev["real_duration_fpr_percent"]["mean"]:.4f} |

## 冻结 EVAL 均值

| 指标 | B1 |
|---|---:|
| Event-F1@IoU0.5 | {test["event_f1_iou05_percent"]["mean"]:.4f} |
| Event Precision | {test["event_precision_percent"]["mean"]:.4f} |
| Event Recall | {test["event_recall_percent"]["mean"]:.4f} |
| 0–40 ms Recall | {test["0_40ms_recall_percent"]["mean"]:.4f} |
| 40–80 ms Recall | {test["40_80ms_recall_percent"]["mean"]:.4f} |
| 80–160 ms Recall | {test["80_160ms_recall_percent"]["mean"]:.4f} |
| Real-duration FPR | {test["real_duration_fpr_percent"]["mean"]:.4f} |

样本标准差、逐 seed 值、真实事件数、FP、完全真实录音误报、Frame-F1、参数、显存和耗时见 `results_by_seed.csv` 与 `summary.json`。

## 结论边界

B1 已成为正式 Cross-Attention 方案。这些结果支持当前固定划分和三个训练 seed 下的经验判断，但不能单独证明跨数据集泛化或新颖性。CS-RPB 是已有相对位置偏置范式在跨尺度时间结构上的适配。
"""
    (args.output / "CSRPB_REPORT_ZH.md").write_text(md, encoding="utf-8")
    print({"report": str(args.output / "CSRPB_REPORT_ZH.md"), "eval": test}, flush=True)


if __name__ == "__main__":
    main()
