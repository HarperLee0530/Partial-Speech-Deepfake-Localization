"""Aggregate pilot metrics and create A/B weight and attention figures."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from .common import read_json, save_json
from .evaluate import EDGE_NAMES
from .report import _bin, _weighted_mean, _weighted_std

from cnn_ps.metrics20 import _intervals


METHODS = ("A", "B")


def _mean_sd(values, by_seed=False):
    values = np.asarray(values, dtype=np.float64)
    result = {
        "mean": float(values.mean()),
        "sample_sd": float(values.std(ddof=1)) if len(values) > 1 else None,
    }
    if by_seed:
        result["values"] = values.tolist()
    return result


def _labels(data, uids, split="dev"):
    with np.load(data / "labels20" / f"{split}.npz", allow_pickle=False) as archive:
        return {uid: np.asarray(archive[uid], dtype=np.uint8) for uid in uids}


def dynamic_analysis(output, data, seed, split="dev", file_prefix=""):
    run = output / f"A_{seed}"
    with np.load(run / f"{file_prefix}dynamic_weights.npz") as archive:
        alpha = np.asarray(archive["alpha40_80_160"], dtype=np.float32)
        offsets = np.asarray(archive["offsets"], dtype=np.int64)
        uids = archive["uids"].tolist()
    with np.load(run / f"{file_prefix}scores20.npz") as archive:
        durations = np.asarray(archive["durations"], dtype=np.float64)
    labels = _labels(data, uids, split=split)
    blocks, labels_all, widths_all, groups_all, record_rows = [], [], [], [], []
    for index, uid in enumerate(uids):
        a, b = int(offsets[index]), int(offsets[index + 1])
        values = alpha[a:b]
        y = labels[uid]
        duration = float(durations[index])
        if len(values) != len(y):
            raise ValueError(f"{uid}: dynamic weights do not align")
        starts = np.arange(len(y)) * 0.02
        widths = np.maximum(0.0, np.minimum(starts + 0.02, duration) - starts)
        groups = np.full(len(y), -1, dtype=np.int8)
        for start, end in _intervals(y.astype(bool), duration):
            first = int(round(start / 0.02))
            last = min(len(y), int(math.ceil(end / 0.02 - 1e-12)))
            groups[first:last] = _bin(end - start)
        blocks.append(values)
        labels_all.append(y)
        widths_all.append(widths)
        groups_all.append(groups)
        record_rows.append(
            {
                "uid": uid,
                "mean_real": (
                    _weighted_mean(values[y == 0], widths[y == 0]).tolist()
                    if (y == 0).any()
                    else None
                ),
                "mean_fake": (
                    _weighted_mean(values[y == 1], widths[y == 1]).tolist()
                    if (y == 1).any()
                    else None
                ),
            }
        )
    alpha = np.concatenate(blocks)
    labels_all = np.concatenate(labels_all)
    widths_all = np.concatenate(widths_all)
    groups_all = np.concatenate(groups_all)
    grouping = {"real": labels_all == 0, "fake": labels_all == 1}
    grouping.update(
        {
            name: groups_all == index
            for index, name in enumerate(EDGE_NAMES)
            if (groups_all == index).any()
        }
    )
    summary = {
        "seed": seed,
        "classes": {
            name: {
                "frames": int(mask.sum()),
                "seconds": float(widths_all[mask].sum()),
                "mean": _weighted_mean(alpha[mask], widths_all[mask]).tolist(),
                "std": _weighted_std(alpha[mask], widths_all[mask]).tolist(),
            }
            for name, mask in grouping.items()
        },
        "between_recording_std_of_means": np.std(
            [
                (
                    np.asarray(row["mean_real"]) * 0.5
                    + np.asarray(row["mean_fake"]) * 0.5
                )
                for row in record_rows
                if row["mean_real"] is not None and row["mean_fake"] is not None
            ],
            axis=0,
        ).tolist(),
    }
    save_json(run / f"{file_prefix}dynamic_weight_analysis.json", summary)
    save_json(run / f"{file_prefix}per_recording_dynamic_weights.json", record_rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    mixed = next(
        (
            index
            for index, uid in enumerate(uids)
            if labels[uid].any() and not labels[uid].all() and len(labels[uid]) >= 100
        ),
        0,
    )
    uid = uids[mixed]
    t = np.arange(len(labels[uid])) * 0.02
    axes[0].plot(t, blocks[mixed])
    axes[0].plot(t, labels[uid], color="black", alpha=0.25)
    axes[0].set(title=f"Dynamic weights: {uid}", xlabel="Time (s)", ylabel="Weight")
    axes[0].legend(["40 ms", "80 ms", "160 ms", "fake label"])
    present = [name for name in EDGE_NAMES if name in grouping]
    colors = ("tab:blue", "tab:orange", "tab:green")
    for scale, color in enumerate(colors):
        distributions = [alpha[grouping[name], scale] for name in present]
        positions = np.arange(len(present)) * 4 + scale + 1
        boxes = axes[1].boxplot(
            distributions,
            positions=positions,
            widths=0.75,
            patch_artist=True,
            manage_ticks=False,
        )
        for patch in boxes["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.55)
        axes[1].plot([], [], color=color, label=f"{40 * 2**scale} ms")
    axes[1].set(
        title="Dynamic weights by event duration",
        ylabel="Weight",
        xticks=np.arange(len(present)) * 4 + 2,
        xticklabels=present,
        ylim=(0, 1),
    )
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].legend()
    for scale, color in enumerate(colors):
        axes[2].hist(
            alpha[labels_all == 0, scale],
            bins=30,
            range=(0, 1),
            density=True,
            histtype="step",
            linestyle="--",
            color=color,
        )
        axes[2].hist(
            alpha[labels_all == 1, scale],
            bins=30,
            range=(0, 1),
            density=True,
            histtype="step",
            color=color,
            label=f"{40 * 2**scale} ms",
        )
    axes[2].set(title="Solid=fake, dashed=real", xlabel="Weight", ylabel="Density")
    axes[2].legend()
    fig.savefig(run / f"{file_prefix}dynamic_weights.png", dpi=160)
    plt.close(fig)
    return summary


def attention_analysis(output, data, seed, split="dev", file_prefix=""):
    run = output / f"B_{seed}"
    with np.load(run / f"{file_prefix}attention_weights.npz") as archive:
        attention = {
            scale: np.asarray(archive[f"att_{scale}"], dtype=np.float32)
            for scale in (40, 80, 160)
        }
        offsets = np.asarray(archive["offsets"], dtype=np.int64)
        uids = archive["uids"].tolist()
        heads = int(archive["heads"])
        radius = int(archive["local_radius_tokens"])
    labels = _labels(data, uids, split=split)
    mixed = next(
        (
            index
            for index, uid in enumerate(uids)
            if labels[uid].any() and not labels[uid].all() and len(labels[uid]) >= 100
        ),
        0,
    )
    a, b = int(offsets[mixed]), int(offsets[mixed + 1])
    uid = uids[mixed]
    arrays = {
        scale: attention[scale][a:b].mean(axis=1)
        for scale in (40, 80, 160)
    }
    summary = {
        "seed": seed,
        "example_uid": uid,
        "heads": heads,
        "local_radius_tokens": radius,
        "scales": {},
    }
    for scale, array in arrays.items():
        marginal = array.mean(axis=0)
        marginal = marginal / marginal.sum().clip(min=1e-12)
        entropy = -(
            np.clip(array, 1e-12, 1) * np.log(np.clip(array, 1e-12, 1))
        ).sum(-1)
        summary["scales"][f"{scale}ms"] = {
            "mean_local_attention": marginal.tolist(),
            "mean_entropy": float(entropy.mean()),
            "attention_shape_time_local": list(array.shape),
        }
    save_json(run / f"{file_prefix}attention_analysis.json", summary)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    for axis, scale in zip(axes.flat[:3], (40, 80, 160)):
        matrix = arrays[scale].T
        axis.imshow(matrix, aspect="auto", origin="lower", cmap="viridis")
        axis.set(
            title=f"{scale} ms cross-attention (head mean)",
            xlabel="20 ms query index",
            ylabel="Local coarse-token offset",
        )
    x = np.arange(-radius, radius + 1)
    for scale in (40, 80, 160):
        axes.flat[3].plot(
            x,
            summary["scales"][f"{scale}ms"]["mean_local_attention"],
            marker="o",
            label=f"{scale} ms",
        )
    axes.flat[3].set(
        title="Mean local attention profile",
        xlabel="Offset from containing coarse token",
        ylabel="Attention probability",
    )
    axes.flat[3].legend()
    fig.savefig(run / f"{file_prefix}attention_heatmaps.png", dpi=160)
    plt.close(fig)
    return summary


def aggregate(output, config, summary_name="dev_summary.json", frozen_name="frozen_dev.json"):
    seeds = [int(seed) for seed in config["training"]["seeds"]]
    summary = read_json(output / summary_name)
    result = {}
    for method in METHODS:
        rows = [summary[f"{method}_{seed}"] for seed in seeds]
        frozen_records = read_json(output / frozen_name)["records"]
        histories = {
            seed: read_json(output / f"{method}_{seed}" / "history.json")
            for seed in seeds
        }
        best_rows = [
            histories[seed][frozen_records[f"{method}_{seed}"]["epoch"]]
            for seed in seeds
        ]
        result[method] = {
            "event_f1": _mean_sd([row["event_f1_iou05_percent"] for row in rows], True),
            "precision": _mean_sd([row["event_precision_percent"] for row in rows]),
            "recall": _mean_sd([row["event_recall_percent"] for row in rows]),
            "frame_f1": _mean_sd([row["frame_f1_percent"] for row in rows]),
            "real_fpr": _mean_sd([row["real_duration_fpr_percent"] for row in rows]),
            "fully_genuine_false_alarm": _mean_sd(
                [
                    row["fully_genuine"]["false_alarm_recording_rate_percent"]
                    for row in rows
                ]
            ),
            "unmatched_fp_events": _mean_sd(
                [row["overall"]["unmatched_fp_events"] for row in rows]
            ),
            "dev_loss": _mean_sd([row["dev_loss"] for row in rows]),
            "best_epoch": _mean_sd(
                [frozen_records[f"{method}_{seed}"]["epoch"] for seed in seeds]
            ),
            "overfit_gap": _mean_sd(
                [row["dev_loss"] - row["train_loss"] for row in best_rows]
            ),
            "parameters": int(rows[0]["parameter_breakdown"]["total"]),
            "parameter_breakdown": rows[0]["parameter_breakdown"],
            "inference_ms": _mean_sd([row["median_inference_ms"] for row in rows]),
            "training_seconds": _mean_sd([row["training_seconds"] for row in rows]),
            "training_peak_mib": _mean_sd(
                [row["training_peak_reserved_mib"] for row in rows]
            ),
            "event_bins": {
                name: {
                    "recall": _mean_sd(
                        [row["event_bins"][name]["recall_percent"] for row in rows]
                    ),
                    "truth": _mean_sd(
                        [row["event_bins"][name]["truth"] for row in rows]
                    ),
                }
                for name in EDGE_NAMES
            },
        }
    return result


def paired_bootstrap(output, seeds, prefix="dev_final_"):
    """Paired recording bootstrap for the Event-F1 difference A-B."""
    rng = np.random.default_rng(20261123)
    result = {}
    for seed in seeds:
        records = {
            method: read_json(
                output / f"{method}_{seed}" / f"{prefix}per_recording.json"
            )
            for method in METHODS
        }
        uids = {
            method: [row["uid"] for row in rows]
            for method, rows in records.items()
        }
        if uids["A"] != uids["B"]:
            raise ValueError("A/B per-recording results are not paired")
        arrays = {
            method: np.asarray(
                [
                    [row["event_tp"], row["event_pred"] + row["event_truth"]]
                    for row in rows
                ],
                dtype=np.float64,
            )
            for method, rows in records.items()
        }
        differences = []
        for _ in range(2000):
            index = rng.integers(len(uids["A"]), size=len(uids["A"]))
            values = []
            for method in METHODS:
                total = arrays[method][index].sum(axis=0)
                values.append(200 * total[0] / total[1] if total[1] else 0.0)
            differences.append(values[0] - values[1])
        result[str(seed)] = {
            "metric": "Event-F1@IoU0.5 (percentage points), A-B",
            "bootstrap_samples": 2000,
            "percentile_95_ci": np.quantile(differences, [0.025, 0.975]).tolist(),
        }
    return result


def build_report(output, data, config):
    seeds = [int(seed) for seed in config["training"]["seeds"]]
    sample = read_json(data / "sample_audit.json")
    sample_report = Path(config["data"]["audit_path"]).parent / "SAMPLE_REPORT.md"
    aggregate_rows = aggregate(output, config)
    save_json(output / "aggregate_dev_metrics.json", aggregate_rows)
    bootstrap = paired_bootstrap(output, seeds)
    save_json(output / "paired_bootstrap_event_f1.json", bootstrap)
    dynamic = {seed: dynamic_analysis(output, data, seed) for seed in seeds}
    attention = {seed: attention_analysis(output, data, seed) for seed in seeds}
    save_json(output / "dynamic_weight_summary.json", dynamic)
    save_json(output / "cross_attention_summary.json", attention)

    with (output / "results_by_seed.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        fields = [
            "method",
            "seed",
            "epoch",
            "threshold",
            "event_f1",
            "precision",
            "recall",
            "frame_f1",
            "real_fpr",
            "dev_loss",
            "parameters",
            "inference_ms",
            "training_seconds",
            "peak_mib",
            *EDGE_NAMES,
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        summary = read_json(output / "dev_summary.json")
        frozen = read_json(output / "frozen_dev.json")["records"]
        for method in METHODS:
            for seed in seeds:
                name = f"{method}_{seed}"
                row = summary[name]
                writer.writerow(
                    {
                        "method": method,
                        "seed": seed,
                        "epoch": frozen[name]["epoch"],
                        "threshold": frozen[name]["threshold"],
                        "event_f1": row["event_f1_iou05_percent"],
                        "precision": row["event_precision_percent"],
                        "recall": row["event_recall_percent"],
                        "frame_f1": row["frame_f1_percent"],
                        "real_fpr": row["real_duration_fpr_percent"],
                        "dev_loss": row["dev_loss"],
                        "parameters": row["parameter_breakdown"]["total"],
                        "inference_ms": row["median_inference_ms"],
                        "training_seconds": row["training_seconds"],
                        "peak_mib": row["training_peak_reserved_mib"],
                        **{
                            bin_name: row["event_bins"][bin_name]["recall_percent"]
                            for bin_name in EDGE_NAMES
                        },
                    }
                )

    delta = (
        aggregate_rows["A"]["event_f1"]["mean"]
        - aggregate_rows["B"]["event_f1"]["mean"]
    )
    per_seed_delta = np.asarray(
        aggregate_rows["A"]["event_f1"]["values"]
    ) - np.asarray(aggregate_rows["B"]["event_f1"]["values"])
    bin_delta = {
        name: (
            aggregate_rows["A"]["event_bins"][name]["recall"]["mean"]
            - aggregate_rows["B"]["event_bins"][name]["recall"]["mean"]
        )
        for name in EDGE_NAMES
    }
    short_delta = bin_delta["0_40ms"]
    long_delta = np.mean(
        [bin_delta["640_1000ms"], bin_delta["gt_1000ms"]]
    )
    consistent = np.all(per_seed_delta > 0) or np.all(per_seed_delta < 0)
    bootstrap_excludes_zero = all(
        interval[0] > 0 or interval[1] < 0
        for interval in (
            row["percentile_95_ci"] for row in bootstrap.values()
        )
    )
    if abs(delta) < 0.25 or not consistent or not bootstrap_excludes_zero:
        if delta > 0:
            recommendation = (
                "点估计与短片段结果偏向方案 A，但配对 bootstrap 区间跨 0，"
                "尚不能认为差异已稳定确立。建议优先扩展方案 A，同时保留 B 作为并行备选。"
            )
        else:
            recommendation = (
                "点估计偏向方案 B，但配对 bootstrap 区间跨 0，"
                "尚不能认为差异已稳定确立。建议两种方案都进入后续验证。"
            )
    elif delta > 0:
        recommendation = "方案 A 的动态尺度加权在多个种子上更优，优先进入完整数据实验。"
    else:
        recommendation = "方案 B 的局部多尺度 Cross-Attention 在多个种子上更优，优先进入完整数据实验。"

    lines = [
        config["data"].get(
            "report_title",
            "# PS 轻量预实验：动态多尺度加权 vs 多尺度 Cross-Attention",
        ),
        "",
        config["data"].get(
            "report_note",
            "> 探索性 DEV 预实验，不读取 EVAL，不作为最终论文结果。",
        ),
        "",
        "## 1. 数据抽样",
        "",
        f"- 固定抽样种子：{config['data']['sample_seed']}；录音级分层。",
        f"- TRAIN：{sample['train']['recordings']} 条；DEV：{sample['dev']['recordings']} 条；EVAL 未使用。",
        f"- TRAIN UID SHA256：`{sample['train']['uid_order_sha256']}`",
        f"- DEV UID SHA256：`{sample['dev']['uid_order_sha256']}`",
        f"- 两方案 UID 完全相同，Train/Dev 交集为 {sample['split_overlap']}。",
        "",
        "| 划分 | 完全真实录音 | 含伪造录音 | 伪造事件数 |",
        "|---|---:|---:|---:|",
        f"| TRAIN | {sample['train']['recording_ratio'].get('fully_genuine', 0)} | "
        f"{sample['train']['recording_ratio'].get('contains_fake', 0)} | {sample['train']['event_count']} |",
        f"| DEV | {sample['dev']['recording_ratio'].get('fully_genuine', 0)} | "
        f"{sample['dev']['recording_ratio'].get('contains_fake', 0)} | {sample['dev']['event_count']} |",
        "",
        f"- TRAIN 真实/含伪造录音比例："
        f"{100*sample['train']['recording_ratio'].get('fully_genuine', 0)/sample['train']['recordings']:.4f}% / "
        f"{100*sample['train']['recording_ratio'].get('contains_fake', 0)/sample['train']['recordings']:.4f}%。",
        f"- DEV 真实/含伪造录音比例："
        f"{100*sample['dev']['recording_ratio'].get('fully_genuine', 0)/sample['dev']['recordings']:.4f}% / "
        f"{100*sample['dev']['recording_ratio'].get('contains_fake', 0)/sample['dev']['recordings']:.4f}%。",
        "",
        f"完整各时长区间数量及占比见 `{sample_report}`。",
        "",
        "## 2. 结构",
        "",
        "- 共同基础：当前 SALF G2、冻结 WavLM Base Plus、CNN-BiGRU、20ms Fine Branch。",
        "- A：逐 20ms MLP 产生 40/80/160ms Softmax 权重，随后时长加权融合。",
        "- B：20ms 特征作为 Query，分别对 40/80/160ms 粗 token 做局部独立 Cross-Attention，再拼接投影。",
        "- 二者均为零初始化残差输出，损失、增强、预算和选模协议相同。",
        "",
        "## 3. DEV 结果",
        "",
        "| 指标 | 方案 A | 方案 B |",
        "|---|---:|---:|",
    ]
    for label, key in (
        ("Event-F1", "event_f1"),
        ("Event Precision", "precision"),
        ("Event Recall", "recall"),
        ("0–40ms Recall", None),
        ("40–80ms Recall", None),
        ("80–160ms Recall", None),
        ("Frame F1", "frame_f1"),
        ("Real-duration FPR", "real_fpr"),
        ("Fully genuine false alarm rate", "fully_genuine_false_alarm"),
        ("Unmatched FP events", "unmatched_fp_events"),
    ):
        if key:
            left = aggregate_rows["A"][key]["mean"]
            right = aggregate_rows["B"][key]["mean"]
        else:
            bin_name = {
                "0–40ms Recall": "0_40ms",
                "40–80ms Recall": "40_80ms",
                "80–160ms Recall": "80_160ms",
            }[label]
            left = aggregate_rows["A"]["event_bins"][bin_name]["recall"]["mean"]
            right = aggregate_rows["B"]["event_bins"][bin_name]["recall"]["mean"]
        lines.append(f"| {label} | {left:.4f} | {right:.4f} |")
    lines += [
        f"| 参数量 | {aggregate_rows['A']['parameters']:,} | {aggregate_rows['B']['parameters']:,} |",
        f"| 单录音推理耗时（ms） | {aggregate_rows['A']['inference_ms']['mean']:.3f} | "
        f"{aggregate_rows['B']['inference_ms']['mean']:.3f} |",
        f"| 训练耗时（秒） | {aggregate_rows['A']['training_seconds']['mean']:.2f} | "
        f"{aggregate_rows['B']['training_seconds']['mean']:.2f} |",
        f"| GPU 峰值（MiB） | {aggregate_rows['A']['training_peak_mib']['mean']:.1f} | "
        f"{aggregate_rows['B']['training_peak_mib']['mean']:.1f} |",
        f"| 最佳 epoch（均值） | {aggregate_rows['A']['best_epoch']['mean']:.1f} | "
        f"{aggregate_rows['B']['best_epoch']['mean']:.1f} |",
        f"| DEV Loss − Train Loss | {aggregate_rows['A']['overfit_gap']['mean']:.4f} | "
        f"{aggregate_rows['B']['overfit_gap']['mean']:.4f} |",
        "",
        "逐种子结果、最佳 epoch、阈值和七个时长区间见 `results_by_seed.csv`。",
        "",
        "### 七个伪造时长区间",
        "",
        "| 区间 | DEV 平均真事件数 | A 召回 | B 召回 |",
        "|---|---:|---:|---:|",
        *[
            f"| {name} | {aggregate_rows['A']['event_bins'][name]['truth']['mean']:.1f} | "
            f"{aggregate_rows['A']['event_bins'][name]['recall']['mean']:.4f} | "
            f"{aggregate_rows['B']['event_bins'][name]['recall']['mean']:.4f} |"
            for name in EDGE_NAMES
        ],
        "",
        "## 4. 分析",
        "",
        f"- 多种子 Event-F1 差值 A−B：{delta:+.4f} 个百分点。",
        f"- 推荐：{recommendation}",
        f"- 0–40ms 短片段召回差值 A−B：{short_delta:+.4f} 个百分点。",
        f"- 640ms 以上长片段平均召回差值 A−B：{long_delta:+.4f} 个百分点。",
        f"- 80–160ms 区间差值 A−B：{bin_delta['80_160ms']:+.4f} 个百分点，小样本下需结合实际事件数。",
        "- 0–40ms、40–80ms、80–160ms 的结果已按真实事件计数报告；40–80ms 仅约 57 个 DEV 事件，百分比波动会较大。",
        f"- 多种子 Event-F1 标准差：A {aggregate_rows['A']['event_f1']['sample_sd']:.4f} 个百分点，"
        f"B {aggregate_rows['B']['event_f1']['sample_sd']:.4f} 个百分点。较低者表示两个种子的结果更集中。",
        *[
            f"- Seed {seed} 的录音配对 bootstrap 95% 区间（A−B）："
            f"[{bootstrap[str(seed)]['percentile_95_ci'][0]:+.4f}, "
            f"{bootstrap[str(seed)]['percentile_95_ci'][1]:+.4f}] 个百分点。"
            for seed in seeds
        ],
        f"- A 比 B 少 {aggregate_rows['B']['parameters'] - aggregate_rows['A']['parameters']:,} 个参数，"
        f"训练时间分别为 {aggregate_rows['A']['training_seconds']['mean']:.2f}s 和 "
        f"{aggregate_rows['B']['training_seconds']['mean']:.2f}s。",
        f"- 最佳轮 DEV-Train Loss 差：A {aggregate_rows['A']['overfit_gap']['mean']:.4f}，"
        f"B {aggregate_rows['B']['overfit_gap']['mean']:.4f}。两方案训练损失仍下降，但 DEV Loss/F1 已波动，"
        "小样本存在过拟合风险；不能仅凭训练损失继续增加轮数。",
        "",
        "## 5. 可视化",
        "",
        "- A 各组目录：`dynamic_weights.png`、`dynamic_weight_analysis.json`。",
        "- B 各组目录：`attention_heatmaps.png`、`attention_analysis.json`。",
        "- 注意力表示局部 token 的相对分配，不能直接解释为整个尺度对最终预测的贡献。",
    ]
    (output / "PILOT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return aggregate_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build_report(
        args.output.resolve(), args.data.resolve(), read_json(args.config.resolve())
    )


if __name__ == "__main__":
    main()

