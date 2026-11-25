"""Report REBR results for one or more frozen detector runs."""
from __future__ import annotations

import argparse
from pathlib import Path

from .common import read_json, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stage", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--detectors", nargs="+", default=["A", "B"])
    args = parser.parse_args()
    root = args.output.resolve()
    detectors = tuple(args.detectors)
    results = {
        detector: read_json(root / detector / "summary.json")
        for detector in detectors
    }
    save_json(root / "comparison.json", results)
    lines = [
        (
            "# REBR 全量实验：冻结检测器上的事件边界残差修正"
            if args.stage == "full"
            else "# REBR 轻量预实验：冻结检测器上的事件边界残差修正"
        ),
        "",
        (
            "> 完整 PS train/dev；REBR 训练来自同一检测器已经见过的 train 预测，明确为 **non-OOF**。"
            if args.stage == "full"
            else "> Dev-only；训练来自同一检测器在 800 条 train UID 上的预测，明确为 **non-OOF**。"
        ),
        "",
        "## 固定条件",
        "",
        "| 检测器 | Checkpoint | Seed | 固定 tau | Train 匹配候选 | Train 未匹配候选 | Dev 候选 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for method in detectors:
        row = results[method]
        lines.append(
            f"| {method} | `{row['detector_checkpoint_sha256']}` | {row['detector_seed']} | "
            f"{row['tau']:.10f} | {row['train_matched_candidates']} | "
            f"{row['train_unmatched_candidates']} | {row['dev_candidates']} |"
        )
    lines += [
        "",
        "## Dev 主结果",
        "",
        "| 检测器 | 方法 | Event-F1@0.5 | Event-F1@0.75 | Event-F1@0.9 | Duration F1 | Real FPR |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for method in detectors:
        for correction in ("R0", "R1", "R2"):
            row = results[method]["best"][correction]
            lines.append(
                f"| {method} | {correction} | {row['main_mask_event_f1_iou05']:.4f} | "
                f"{row['main_mask_event_f1_iou075']:.4f} | {row['main_mask_event_f1_iou09']:.4f} | "
                f"{row['duration_f1']:.4f} | {row['real_duration_fpr']:.4f} |"
            )
    lines += [
        "",
        "## 相同候选直接评估（取并集前）",
        "",
        "| 检测器 | 方法 | Candidate Event-F1@0.5 | Candidate Event-F1@0.75 | Candidate Event-F1@0.9 |",
        "|---|---|---:|---:|---:|",
    ]
    for method in detectors:
        for correction in ("R0", "R1", "R2"):
            row = results[method]["best"][correction]["candidates_only"]
            lines.append(
                f"| {method} | {correction} | {row['candidate_event_f1_iou05']:.4f} | "
                f"{row['candidate_event_f1_iou075']:.4f} | {row['candidate_event_f1_iou09']:.4f} |"
            )
    lines += [
        "",
        "## 短事件召回（主 mask）",
        "",
        "| 检测器 | 方法 | 0–40ms | 40–80ms | 80–160ms |",
        "|---|---|---:|---:|---:|",
    ]
    for method in detectors:
        for correction in ("R0", "R1", "R2"):
            row = results[method]["best"][correction]["event_bins"]
            lines.append(
                f"| {method} | {correction} | {row['0_40ms']['recall']:.4f} | "
                f"{row['40_80ms']['recall']:.4f} | {row['80_160ms']['recall']:.4f} |"
            )
    lines += [
        "",
        "## 边界与回退",
        "",
        "| 检测器 | R1 起点/终点帧偏移 | 选中 epoch | R2 fallback | 起点 MAE 前→后 ms | 终点 MAE 前→后 ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in detectors:
        row = results[method]
        boundary = row["boundary_pair_summary"]
        r1 = row["r1_offsets_frames"]
        lines.append(
            f"| {method} | {r1['start']:+.4f} / {r1['end']:+.4f} | {row['best_epoch']} | "
            f"{row['r2_fallback_count']} | {boundary['pre_start_mae_ms']:.4f} → "
            f"{boundary['post_start_mae_ms']:.4f} | {boundary['pre_end_mae_ms']:.4f} → "
            f"{boundary['post_end_mae_ms']:.4f} |"
        )
    lines += [
        "",
        "## 判读",
        "",
        "- R0 与 R1 相同表示训练匹配对的中位起点/终点偏移都是 0；不要把 R1 当作额外有效收益。",
        "- Candidate-only 指标用于区分边界修正本身与“多个修正候选回填后合并”的影响。",
        "- 本实验训练数据来自同一检测器已经见过的 800 条 train 录音，属于 non-OOF；不能把 Dev 改善当作外部泛化。",
        "- 固定配对边界 MAE 的极小绝对值说明原始候选在 Dev 上大多已经落在正确 20ms 边界；主要收益须结合主 mask 和 candidate-only F1 判断。",
    ]
    for method in detectors:
        row = results[method]
        boundary = row["boundary_pair_summary"]
        lines += [
            "",
            f"### Detector {method}",
            "",
            f"- 训练匹配/未匹配候选：{row['train_matched_candidates']} / {row['train_unmatched_candidates']}",
            f"- 训练目标超出 ±80ms：{row['training_target_outside_80ms']} 个；"
            f"R2 原始输出超出 ±80ms：{row['raw_output_outside_80ms']} 个。",
            f"- R2 fallback：{row['r2_fallback_count']} / {row['dev_candidates']}，"
            f"原因：{row['r2_fallback_reasons']}。",
            f"- 原始起点/终点已准确：{boundary['start_exact_before']} / {boundary['end_exact_before']}。",
            f"- 起点改善/恶化/不变：{boundary['start_improved']} / {boundary['start_worsened']} / {boundary['start_unchanged']}；"
            f"终点改善/恶化/不变：{boundary['end_improved']} / {boundary['end_worsened']} / {boundary['end_unchanged']}。",
            f"- 候选数：{row['candidate_counts']['original']}；修正后候选数：{row['candidate_counts']['corrected']}；"
            f"主 mask 合并后事件数：{row['union_event_count_r2']}。",
            f"- REBR 额外耗时：约 {row['correction_inference_ms_per_candidate']:.4f} ms/候选。",
        ]
    if all("eval" in results[method] for method in detectors):
        lines += [
            "",
            "## 冻结 EVAL 主结果",
            "",
            "| 检测器 | 方法 | Event-F1@0.5 | Event-F1@0.75 | Event-F1@0.9 | Duration F1 | Real FPR |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for method in detectors:
            for correction in ("R0", "R1", "R2"):
                row = results[method]["eval"][correction]["main_mask"]
                lines.append(
                    f"| {method} | {correction} | {row['main_mask_event_f1_iou05']:.4f} | "
                    f"{row['main_mask_event_f1_iou075']:.4f} | {row['main_mask_event_f1_iou09']:.4f} | "
                    f"{row['duration_f1']:.4f} | {row['real_duration_fpr']:.4f} |"
                )
        lines += [
            "",
            "### EVAL 相同修正候选直接评估",
            "",
            "| 检测器 | 方法 | Candidate Event-F1@0.5 |",
            "|---|---|---:|",
        ]
        for method in detectors:
            for correction in ("R0", "R1", "R2"):
                row = results[method]["eval"][correction]["candidates_only"]
                lines.append(
                    f"| {method} | {correction} | {row['candidate_event_f1_iou05']:.4f} |"
                )
        lines += [
            "",
            "### 冻结 EVAL 短事件召回",
            "",
            "| 检测器 | 方法 | 0–40ms | 40–80ms | 80–160ms |",
            "|---|---|---:|---:|---:|",
        ]
        for method in detectors:
            for correction in ("R0", "R1", "R2"):
                row = results[method]["eval"][correction]["main_mask"]["event_bins"]
                lines.append(
                    f"| {method} | {correction} | {row['0_40ms']['recall']:.4f} | "
                    f"{row['40_80ms']['recall']:.4f} | {row['80_160ms']['recall']:.4f} |"
                )
        lines += [
            "",
            "### 冻结 EVAL 七档召回（R0 → R2）",
            "",
        ]
        for method in detectors:
            lines += [
                f"**Detector {method}**",
                "",
                "| 区间 | 真事件数 | R0 | R2 |",
                "|---|---:|---:|---:|",
            ]
            r0_bins = results[method]["eval"]["R0"]["main_mask"]["event_bins"]
            r2_bins = results[method]["eval"]["R2"]["main_mask"]["event_bins"]
            for name in ("0_40ms", "40_80ms", "80_160ms", "160_320ms",
                         "320_640ms", "640_1000ms", "gt_1000ms"):
                lines.append(
                    f"| {name} | {r2_bins[name]['truth']} | {r0_bins[name]['recall']:.4f} | "
                    f"{r2_bins[name]['recall']:.4f} |"
                )
            lines.append("")
        lines += [
            "",
            "### 冻结 EVAL 候选与回退",
            "",
            "| 检测器 | 原始候选 | 修正候选 | R2 并集事件 | R2 fallback |",
            "|---|---:|---:|---:|---:|",
        ]
        for method in detectors:
            row = results[method]["eval_candidate_counts"]
            lines.append(
                f"| {method} | {row['original']} | {row['corrected']} | "
                f"{row['union_events_r2']} | {results[method]['eval_fallback_count']} |"
            )
    lines += [
        "",
        "训练目标未做 ±80ms 截断；推理时端点位移才限幅。未匹配候选没有构造零偏移训练目标。",
        "R0/R1/R2 使用相同候选、tau、量化、限幅和回退规则。主指标从量化候选并集回填后的 20ms mask 重新计算。",
        "训练集是同一检测器已见过的 train 录音，因此该实验只能作为 REBR 的可实现性和方向性 pilot，不能声称外部泛化。",
    ]
    (root / "REBR_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(detectors), figsize=(5 * len(detectors), 4), layout="constrained")
    if len(detectors) == 1:
        axes = [axes]
    for axis, detector in zip(axes, detectors):
        row = results[detector]["boundary_pair_summary"]
        pre = [row["pre_start_mae_ms"], row["pre_end_mae_ms"]]
        post = [row["post_start_mae_ms"], row["post_end_mae_ms"]]
        x = [0, 1]
        axis.bar([-0.18, 0.82], pre, width=.35, label="Before")
        axis.bar([0.18, 1.18], post, width=.35, label="After")
        axis.set(xticks=x, xticklabels=["Start", "End"], ylabel="MAE (ms)",
                 title=f"Detector {detector}: fixed matched pairs")
        axis.legend()
    fig.savefig(root / "boundary_mae.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

