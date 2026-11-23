"""Aggregate frozen EVAL results and analyze E3 dynamic scale weights."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from .common import REPO, read_json, save_json

from cnn_ps.metrics20 import _intervals


ARMS = ("E0", "A0", "S1", "E2", "E3")
BIN_NAMES = (
    "0_40ms",
    "40_80ms",
    "80_160ms",
    "160_320ms",
    "320_640ms",
    "640_1000ms",
    "gt_1000ms",
)
BIN_EDGES = (0.04, 0.08, 0.16, 0.32, 0.64, 1.0)


def _bin(duration):
    for index, edge in enumerate(BIN_EDGES):
        if duration <= edge + 1e-12:
            return index
    return len(BIN_EDGES)


def _weighted_mean(values, weights):
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    return np.average(values, axis=0, weights=weights) if len(values) else None


def _weighted_std(values, weights):
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if not len(values):
        return None
    mean = np.average(values, axis=0, weights=weights)
    return np.sqrt(np.average((values - mean) ** 2, axis=0, weights=weights))


def analyze_e3_seed(output, data_dir, seed):
    run = output / f"E3_{seed}"
    with np.load(run / "scale_weights.npz") as archive:
        alpha = np.asarray(archive["alpha40_80_160"], dtype=np.float32)
        offsets = np.asarray(archive["offsets"], dtype=np.int64)
        uids = archive["uids"].tolist()
    with np.load(run / "eval_scores20.npz") as archive:
        lengths = np.asarray(archive["lengths"], dtype=np.int64)
        durations = np.asarray(archive["durations"], dtype=np.float64)
    with np.load(data_dir / "labels20" / "eval.npz", allow_pickle=False) as labels:
        labels_by_uid = {uid: np.asarray(labels[uid], dtype=np.uint8) for uid in uids}
    if len(lengths) != len(offsets) - 1 or not np.array_equal(np.diff(offsets), lengths):
        raise ValueError("E3 scale weights do not align with recording lengths")

    all_alpha, all_labels, all_widths, all_groups = [], [], [], []
    record_rows = []
    curves = []
    for index, uid in enumerate(uids):
        a, b = int(offsets[index]), int(offsets[index + 1])
        values = alpha[a:b]
        labels20 = labels_by_uid[uid]
        duration = float(durations[index])
        if len(values) != len(labels20) or not np.isclose(len(values) * 0.02, duration, atol=0.02):
            raise ValueError(f"{uid}: weight/label/duration mismatch")
        starts = np.arange(len(values), dtype=np.float64) * 0.02
        widths = np.maximum(0.0, np.minimum(starts + 0.02, duration) - starts)
        groups = np.full(len(values), -1, dtype=np.int8)
        for start, end in _intervals(labels20.astype(bool), duration):
            first = int(round(start / 0.02))
            last = min(len(values), int(math.ceil(end / 0.02 - 1e-12)))
            groups[first:last] = _bin(end - start)
        all_alpha.append(values)
        all_labels.append(labels20)
        all_widths.append(widths)
        all_groups.append(groups)
        by_class = {
            "all": np.ones(len(values), dtype=bool),
            "real": labels20 == 0,
            "fake": labels20 == 1,
        }
        record_row = {
            "uid": uid,
            "duration": duration,
            "mean": {
                name: _weighted_mean(values[mask], widths[mask]).tolist()
                for name, mask in by_class.items()
                if mask.any()
            },
        }
        record_rows.append(record_row)
        if labels20.any() and not labels20.all():
            t = np.arange(len(values)) * 0.02
            curves.append(
                np.column_stack([t, values, labels20.astype(np.uint8)])
            )

    alpha = np.concatenate(all_alpha)
    labels = np.concatenate(all_labels)
    widths = np.concatenate(all_widths)
    groups = np.concatenate(all_groups)
    masks = {
        "all": np.ones(len(alpha), dtype=bool),
        "real": labels == 0,
        "fake": labels == 1,
    }
    for index, name in enumerate(BIN_NAMES):
        masks[name] = groups == index
    summary = {
        "seed": seed,
        "scales_ms": [40, 80, 160],
        "classes": {
            name: {
                "frames": int(mask.sum()),
                "seconds": float(widths[mask].sum()),
                "mean": _weighted_mean(alpha[mask], widths[mask]).tolist(),
                "std": _weighted_std(alpha[mask], widths[mask]).tolist(),
            }
            for name, mask in masks.items()
            if mask.any()
        },
        "between_recording_std_of_means": (
            np.std([row["mean"]["all"] for row in record_rows], axis=0).tolist()
        ),
        "recordings": len(record_rows),
    }
    if masks["0_40ms"].any() and (masks["640_1000ms"] | masks["gt_1000ms"]).any():
        short_mean = _weighted_mean(alpha[masks["0_40ms"]], widths[masks["0_40ms"]])
        long_mask = masks["640_1000ms"] | masks["gt_1000ms"]
        long_mean = _weighted_mean(alpha[long_mask], widths[long_mask])
        summary["short_vs_long"] = {
            "short_mean": short_mean.tolist(),
            "long_mean": long_mean.tolist(),
            "delta_short_minus_long": (short_mean - long_mean).tolist(),
        }
    save_json(run / "weight_analysis.json", summary)
    save_json(run / "per_recording_weights.json", record_rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    if curves:
        curve = curves[0]
        axes[0, 0].plot(curve[:, 0], curve[:, 1])
        axes[0, 0].plot(
            curve[:, 0], curve[:, 2], color="black", alpha=0.25, linewidth=1
        )
        axes[0, 0].set(
            title="E3 scale weights over time (first mixed recording)",
            xlabel="Time (s)",
            ylabel="Weight",
            ylim=(0, 1),
        )
        axes[0, 0].legend(["40 ms", "80 ms", "160 ms", "fake label"])
    present_bins = [name for name in BIN_NAMES if masks[name].any()]
    for scale, (label, color) in enumerate(
        zip(("40 ms", "80 ms", "160 ms"), ("tab:blue", "tab:orange", "tab:green"))
    ):
        distributions = [alpha[masks[name], scale] for name in present_bins]
        positions = np.arange(len(present_bins)) * 4 + scale + 1
        boxes = axes[0, 1].boxplot(
            distributions,
            positions=positions,
            widths=0.75,
            patch_artist=True,
            manage_ticks=False,
        )
        for patch in boxes["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        axes[0, 1].plot([], [], color=color, label=label)
    axes[0, 1].set(
        title="Scale weights by true event duration",
        ylabel="Weight",
        xticks=np.arange(len(present_bins)) * 4 + 2,
        xticklabels=[name.replace("_", "-") for name in present_bins],
        ylim=(0, 1),
    )
    axes[0, 1].tick_params(axis="x", rotation=35)
    axes[0, 1].legend()
    for scale, color in zip(range(3), ("tab:blue", "tab:orange", "tab:green")):
        axes[1, 0].hist(
            alpha[labels == 0, scale],
            bins=40,
            range=(0, 1),
            density=True,
            histtype="step",
            linestyle="--",
            color=color,
            alpha=0.7,
        )
        axes[1, 0].hist(
            alpha[labels == 1, scale],
            bins=40,
            range=(0, 1),
            density=True,
            histtype="step",
            color=color,
            label=f"{40 * 2**scale} ms",
        )
    axes[1, 0].set(
        title="Scale-weight distributions (solid=fake, dashed=real)",
        xlabel="Weight",
        ylabel="Density",
    )
    axes[1, 0].legend()
    means = np.asarray(
        [row["mean"]["all"] for row in record_rows if "all" in row["mean"]]
    )
    axes[1, 1].plot(
        np.arange(len(means)),
        means[:, 0],
        ".",
        markersize=2,
        label="40 ms",
    )
    axes[1, 1].plot(
        np.arange(len(means)),
        means[:, 1],
        ".",
        markersize=2,
        label="80 ms",
    )
    axes[1, 1].plot(
        np.arange(len(means)),
        means[:, 2],
        ".",
        markersize=2,
        label="160 ms",
    )
    axes[1, 1].set(
        title="Per-recording mean scale weights",
        xlabel="Recording order",
        ylabel="Mean weight",
        ylim=(0, 1),
    )
    axes[1, 1].legend()
    fig.savefig(run / "dynamic_scale_weights.png", dpi=160)
    plt.close(fig)
    return summary


def _mean_sd(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "sample_sd": float(array.std(ddof=1)) if len(array) > 1 else None,
        "values": array.tolist(),
    }


def aggregate(eval_summary, seeds):
    result = {}
    for arm in ARMS:
        runs = [eval_summary[f"{arm}_{seed}"] for seed in seeds]
        result[arm] = {
            "event_f1_iou05_percent": _mean_sd(
                [row["event_f1_iou05_percent"] for row in runs]
            ),
            "event_precision_percent": _mean_sd(
                [row["event_precision_percent"] for row in runs]
            ),
            "event_recall_percent": _mean_sd(
                [row["event_recall_percent"] for row in runs]
            ),
            "frame_f1_percent": _mean_sd(
                [row["frame_f1_percent"] for row in runs]
            ),
            "real_fpr_percent": _mean_sd(
                [row["real_duration_fpr_percent"] for row in runs]
            ),
            "fully_genuine_false_alarm_rate_percent": _mean_sd(
                [
                    row["fully_genuine"]["false_alarm_recording_rate_percent"]
                    for row in runs
                ]
            ),
            "unmatched_fp_events": _mean_sd(
                [row["overall"]["unmatched_fp_events"] for row in runs]
            ),
            "event_bins": {
                name: {
                    "recall_percent": _mean_sd(
                        [row["event_bins"][name]["recall_percent"] for row in runs]
                    ),
                    "truth": _mean_sd(
                        [row["event_bins"][name]["truth"] for row in runs]
                    ),
                }
                for name in BIN_NAMES
            },
        }
    return result


def _fmt(value):
    return "N/A" if value is None or not np.isfinite(value) else f"{value:.4f}"


def _delta(aggregate_rows, left, right, key):
    return (
        aggregate_rows[left][key]["mean"]
        - aggregate_rows[right][key]["mean"]
    )


def build_report(output, data_dir, config):
    seeds = [int(seed) for seed in config["training"]["seeds"]]
    eval_summary = read_json(output / "eval_summary.json")
    frozen = read_json(output / "frozen.json")
    with (output / "results_per_seed.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        fields = [
            "arm",
            "seed",
            "best_epoch",
            "threshold",
            "event_f1",
            "event_precision",
            "event_recall",
            "frame_f1",
            "real_fpr",
            "fully_genuine_false_alarm_rate",
            "unmatched_fp_events",
            *BIN_NAMES,
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for arm in ARMS:
            for seed in seeds:
                name = f"{arm}_{seed}"
                row = eval_summary[name]
                frozen_row = frozen["records"][name]
                writer.writerow(
                    {
                        "arm": arm,
                        "seed": seed,
                        "best_epoch": frozen_row["epoch"],
                        "threshold": frozen_row["threshold"],
                        "event_f1": row["event_f1_iou05_percent"],
                        "event_precision": row["event_precision_percent"],
                        "event_recall": row["event_recall_percent"],
                        "frame_f1": row["frame_f1_percent"],
                        "real_fpr": row["real_duration_fpr_percent"],
                        "fully_genuine_false_alarm_rate": row["fully_genuine"][
                            "false_alarm_recording_rate_percent"
                        ],
                        "unmatched_fp_events": row["overall"][
                            "unmatched_fp_events"
                        ],
                        **{
                            bin_name: row["event_bins"][bin_name]["recall_percent"]
                            for bin_name in BIN_NAMES
                        },
                    }
                )
    aggregate_rows = aggregate(eval_summary, seeds)
    save_json(output / "aggregate_metrics.json", aggregate_rows)

    fields = [
        "arm",
        "event_f1_mean",
        "event_f1_sd",
        "precision_mean",
        "recall_mean",
        "frame_f1_mean",
        "real_fpr_mean",
        "fully_genuine_false_alarm_mean",
        "unmatched_fp_events_mean",
        *BIN_NAMES,
    ]
    with (output / "results.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for arm in ARMS:
            row = aggregate_rows[arm]
            writer.writerow(
                {
                    "arm": arm,
                    "event_f1_mean": row["event_f1_iou05_percent"]["mean"],
                    "event_f1_sd": row["event_f1_iou05_percent"]["sample_sd"],
                    "precision_mean": row["event_precision_percent"]["mean"],
                    "recall_mean": row["event_recall_percent"]["mean"],
                    "frame_f1_mean": row["frame_f1_percent"]["mean"],
                    "real_fpr_mean": row["real_fpr_percent"]["mean"],
                    "fully_genuine_false_alarm_mean": row[
                        "fully_genuine_false_alarm_rate_percent"
                    ]["mean"],
                    "unmatched_fp_events_mean": row["unmatched_fp_events"]["mean"],
                    **{
                        name: row["event_bins"][name]["recall_percent"]["mean"]
                        for name in BIN_NAMES
                    },
                }
            )

    weight_summaries = {}
    for seed in seeds:
        weight_summaries[seed] = analyze_e3_seed(output, data_dir, seed)
    save_json(output / "dynamic_weight_summary.json", weight_summaries)

    lines = [
        "# PS 原生 20 ms 四分辨率定位实验报告",
        "",
        f"实验日期：{config['created']}  ",
        "唯一原生监督：20 ms 标签；160 ms 辅助标签由 20 ms `any(fake)` 聚合。",
        "",
        "## 数据与协议",
        "",
        "- TRAIN：`train_detector + train_edit = 6,345` 条，排除 `train_review`。",
        "- DEV：2,484 条；EVAL：3,562 条；未使用 LPS。",
        "- 每个实验使用 3 个预先固定种子；模型和阈值全部在 DEV 冻结后才读取 EVAL。",
        "- 基础模型固定为当前 SALF G2、冻结 WavLM Base Plus 第 6/9/12 层和 CNN-BiGRU。",
        "",
        "## 最终 EVAL 汇总",
        "",
        "| 实验 | Event-F1 | Precision | Recall | Frame F1 | 0–40ms 召回 | 40–80ms 召回 | 80–160ms 召回 | Real FPR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        row = aggregate_rows[arm]
        lines.append(
            "| {arm} | {ef1} ± {ef1sd} | {prec} | {rec} | {frame} | {b0} | {b1} | {b2} | {fpr} |".format(
                arm=arm,
                ef1=_fmt(row["event_f1_iou05_percent"]["mean"]),
                ef1sd=_fmt(row["event_f1_iou05_percent"]["sample_sd"]),
                prec=_fmt(row["event_precision_percent"]["mean"]),
                rec=_fmt(row["event_recall_percent"]["mean"]),
                frame=_fmt(row["frame_f1_percent"]["mean"]),
                b0=_fmt(row["event_bins"]["0_40ms"]["recall_percent"]["mean"]),
                b1=_fmt(row["event_bins"]["40_80ms"]["recall_percent"]["mean"]),
                b2=_fmt(row["event_bins"]["80_160ms"]["recall_percent"]["mean"]),
                fpr=_fmt(row["real_fpr_percent"]["mean"]),
            )
        )

    d_a0_e0 = _delta(
        aggregate_rows, "A0", "E0", "event_f1_iou05_percent"
    )
    d_s1_a0 = _delta(
        aggregate_rows, "S1", "A0", "event_f1_iou05_percent"
    )
    d_e2_s1 = _delta(
        aggregate_rows, "E2", "S1", "event_f1_iou05_percent"
    )
    d_e3_e2 = _delta(
        aggregate_rows, "E3", "E2", "event_f1_iou05_percent"
    )
    d_short = (
        aggregate_rows["E3"]["event_bins"]["0_40ms"]["recall_percent"]["mean"]
        - aggregate_rows["E0"]["event_bins"]["0_40ms"]["recall_percent"]["mean"]
    )
    medium_bins = ("80_160ms", "160_320ms", "320_640ms", "640_1000ms", "gt_1000ms")
    medium_delta = np.mean(
        [
            aggregate_rows["E3"]["event_bins"][name]["recall_percent"]["mean"]
            - aggregate_rows["E0"]["event_bins"][name]["recall_percent"]["mean"]
            for name in medium_bins
        ]
    )
    lines += [
        "",
        "## 预设问题的直接回答",
        "",
        f"1. E0 统一 20 ms 基线 Event-F1 为 {_fmt(aggregate_rows['E0']['event_f1_iou05_percent']['mean'])}%。",
        f"2. A0 相对 E0 的变化为 {d_a0_e0:+.4f} 个百分点。",
        f"3. S1 相对 A0 的变化为 {d_s1_a0:+.4f} 个百分点。",
        f"4. E2 相对 S1 的变化为 {d_e2_s1:+.4f} 个百分点，用于判断新增 40/80 ms 上下文是否有益。",
        "5. E2 的全局权重结果见上表；不能仅凭结构声称有效。",
        f"6. E3 相对 E2 的变化为 {d_e3_e2:+.4f} 个百分点。",
        f"7. E3 相对 E0 的 0–40 ms 召回变化为 {d_short:+.4f} 个百分点。",
        f"8. E3 相对 E0 的中长片段平均召回变化为 {medium_delta:+.4f} 个百分点。",
        f"9. E3 的 Real-duration FPR 为 {_fmt(aggregate_rows['E3']['real_fpr_percent']['mean'])}%；误报事件和完全真实录音误报见 CSV。",
        "10. E3 动态权重按真实/伪造、七档事件时长、录音间和录音内变化分别记录在 `dynamic_weight_summary.json` 与图中。",
        "",
        "所有结果均来自本轮新数据和新缓存。历史 A0/S1/SALF 结果未参与本表，也未用于计算提升幅度。",
        "",
        "逐种子最佳轮、DEV 冻结阈值和全部指标见 `results_per_seed.csv`；多种子汇总见 `results.csv`。",
        "",
        "## 动态权重图",
        "",
    ]
    for seed in seeds:
        summary = weight_summaries[seed]
        short_long = summary.get("short_vs_long")
        pattern = ""
        if short_long:
            delta = short_long["delta_short_minus_long"]
            short_prefers_small = delta[0] > 0 and delta[2] < 0
            pattern = (
                "短片段同时提高 40 ms 权重并降低 160 ms 权重，支持“短伪造偏向小尺度”。"
                if short_prefers_small
                else "短片段相对长片段没有同时表现为 40 ms 权重更高、160 ms 权重更低，不支持该方向性假设。"
            )
        lines.append(
            f"- Seed {seed}：真实区域平均权重 {np.round(summary['classes']['real']['mean'], 4).tolist()}，"
            f"伪造区域平均权重 {np.round(summary['classes']['fake']['mean'], 4).tolist()}；"
            f"图见 `E3_{seed}/dynamic_scale_weights.png`。{pattern}"
        )
    lines += [
        "",
        "边界定位 MAE 在本轮固定评价协议中没有定义，因此未伪造该指标。",
        "",
        "## 解释约束",
        "",
        "“短伪造更偏向小尺度”和“长伪造更偏向大尺度”只作为待检验假设。最终结论必须依据上面的实际统计量；若结果不支持或跨种子方向不一致，报告中应保留负面结果。",
    ]
    historical_path = (
        REPO
        / "reproductions"
        / "windows_a0_s1_20261121"
        / "fresh_replay"
        / "results.json"
    )
    if historical_path.is_file():
        historical = read_json(historical_path)
        lines += [
            "",
            "## 历史参考（不计入本轮比较）",
            "",
            "以下记录来自旧实验体系，仅作历史定位使用，不参与本轮提升幅度、排名或多模型汇总。",
            "",
            "| 历史实验 | Seed | 历史 EVAL Event-F1 |",
            "|---|---:|---:|",
        ]
        for name in ("A0_666", "A0_667", "S1_666", "S1_667"):
            if name in historical:
                duplicate_seed = name.rsplit("_", 1)[1]
                lines.append(
                    f"| {name.rsplit('_', 1)[0]} | {duplicate_seed} | "
                    f"{_fmt(historical[name]['eval']['event_f1'])} |"
                )
    (output / "FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return aggregate_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    result = build_report(
        args.output.resolve(), args.data.resolve(), read_json(args.config)
    )
    print({"arms": list(result)}, flush=True)


if __name__ == "__main__":
    main()

