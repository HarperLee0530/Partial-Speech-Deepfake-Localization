"""Write the robustness tables, degradation analysis and Chinese report."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .common import read_json, save_json, sha256


CONDITIONS = ("clean", "noise20", "noise10", "mp3_128", "mp3_64")
LABELS = {
    "clean": "Clean",
    "noise20": "Noise 20 dB",
    "noise10": "Noise 10 dB",
    "mp3_128": "MP3 128 kbps",
    "mp3_64": "MP3 64 kbps",
}


def _fmt(value):
    return "N/A" if value is None else f"{float(value):.4f}"


def _metric(condition, method, root):
    folder = root / condition
    if method == "W0":
        return read_json(folder / "w0_metrics.json")
    if method == "B1":
        return read_json(folder / "b1_metrics.json")
    return read_json(folder / "b1_rebr_metrics.json")


def _values(metrics, method):
    if method == "W0":
        return {
            "event_f1": metrics["event_f1_iou05_percent"],
            "precision": metrics["event_precision_percent"],
            "recall": metrics["event_recall_percent"],
            "real_fpr": metrics["real_duration_fpr_percent"],
            "frame_f1": metrics["frame_f1_percent"],
            "bins": metrics["event_bins"],
        }
    if method == "B1":
        return {
            "event_f1": metrics["event_f1_iou05_percent"],
            "precision": metrics["event_precision_percent"],
            "recall": metrics["event_recall_percent"],
            "real_fpr": metrics["real_duration_fpr_percent"],
            "frame_f1": metrics["frame_f1_percent"],
            "bins": metrics["event_bins"],
        }
    return {
        "event_f1": metrics["main_mask_event_f1_iou05"],
        "precision": metrics["event_precision_iou05"],
        "recall": metrics["event_recall_iou05"],
        "real_fpr": metrics["real_duration_fpr"],
        "frame_f1": metrics.get("frame_f1"),
        "bins": {
            name: {
                "truth": row["truth"],
                "matched": row["matched"],
                "recall_percent": row["recall"],
            }
            for name, row in metrics["event_bins"].items()
        },
    }


def build(output):
    output = Path(output)
    summary = read_json(output / "test_summary.json")
    sample = read_json(output / "sample" / "sample_audit.json")
    audio = read_json(output / "condition_audio_audit.json")
    rows = []
    for condition in CONDITIONS:
        for method in ("W0", "B1", "Final"):
            record = _values(_metric(condition, method, output), method)
            rows.append(
                {
                    "condition": condition,
                    "condition_label": LABELS[condition],
                    "method": method,
                    **{
                        key: record[key]
                        for key in ("event_f1", "precision", "recall", "real_fpr", "frame_f1")
                    },
                    "0_40ms_truth": record["bins"].get("0_40ms", {}).get("truth"),
                    "0_40ms_recall": record["bins"].get("0_40ms", {}).get(
                        "recall_percent"
                    ),
                    "40_80ms_truth": record["bins"].get("40_80ms", {}).get("truth"),
                    "40_80ms_recall": record["bins"].get("40_80ms", {}).get(
                        "recall_percent"
                    ),
                    "80_160ms_truth": record["bins"].get("80_160ms", {}).get("truth"),
                    "80_160ms_recall": record["bins"].get("80_160ms", {}).get(
                        "recall_percent"
                    ),
                }
            )
    clean = {
        row["method"]: row["event_f1"] for row in rows if row["condition"] == "clean"
    }
    deltas = [
        {
            **row,
            "delta_f1_vs_clean": row["event_f1"] - clean[row["method"]],
            "relative_f1_drop_percent": (
                100
                * (clean[row["method"]] - row["event_f1"])
                / clean[row["method"]]
                if clean[row["method"]]
                else None
            ),
        }
        for row in rows
    ]
    with (output / "robustness_metrics.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "robustness_deltas.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(deltas[0]))
        writer.writeheader()
        writer.writerows(deltas)
    save_json(output / "robustness_summary.json", {"metrics": rows, "deltas": deltas})

    by_key = {(row["condition"], row["method"]): row for row in deltas}
    lines = [
        "# 冻结模型在声学扰动下的鲁棒性",
        "",
        "## 实验范围",
        "",
        f"- 从完整 PartialSpoof EVAL 固定抽取 {sample['sample_size']} 条录音。",
        f"- 抽样种子：{sample['selection_seed']}。",
        f"- 抽样 UID SHA256：`{sample['selected_uid_order_sha256']}`。",
        "- 所有条件、所有模型使用完全相同的 UID 与原始 20 ms 标签。",
        "- W0、B1、B1+REBR 均使用 seed 666 的既有 checkpoint。",
        "- 不重新训练、不重新选 epoch、不重新校准阈值。",
        "",
        "## 抽样分布",
        "",
        "| 类型 | 录音数 |",
        "|---|---:|",
    ]
    for name, count in sample["mixture_counts"].items():
        lines.append(f"| {name} | {count} |")
    lines += [
        "",
        "| 伪造时长档 | 抽样后事件数 |",
        "|---|---:|",
    ]
    for name, count in sample["event_counts_by_native20_duration"].items():
        lines.append(f"| {name} | {count} |")
    lines += [
        "",
        "## Event-F1@IoU0.5",
        "",
        "| 条件 | W0 | B1 | Final: B1+REBR |",
        "|---|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        lines.append(
            f"| {LABELS[condition]} | "
            f"{_fmt(by_key[(condition, 'W0')]['event_f1'])} | "
            f"{_fmt(by_key[(condition, 'B1')]['event_f1'])} | "
            f"{_fmt(by_key[(condition, 'Final')]['event_f1'])} |"
        )
    lines += [
        "",
        "## 相对各自 Clean 的 ΔF1",
        "",
        "| 条件 | ΔW0 | ΔB1 | ΔFinal |",
        "|---|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        lines.append(
            f"| {LABELS[condition]} | "
            f"{_fmt(by_key[(condition, 'W0')]['delta_f1_vs_clean'])} | "
            f"{_fmt(by_key[(condition, 'B1')]['delta_f1_vs_clean'])} | "
            f"{_fmt(by_key[(condition, 'Final')]['delta_f1_vs_clean'])} |"
        )
    lines += [
        "",
        "ΔF1 为扰动条件 Event-F1 减去同一模型 Clean Event-F1，负值表示性能下降。",
        "",
        "## Real-duration FPR",
        "",
        "| 条件 | W0 | B1 | Final |",
        "|---|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        lines.append(
            f"| {LABELS[condition]} | "
            f"{_fmt(by_key[(condition, 'W0')]['real_fpr'])} | "
            f"{_fmt(by_key[(condition, 'B1')]['real_fpr'])} | "
            f"{_fmt(by_key[(condition, 'Final')]['real_fpr'])} |"
        )
    lines += [
        "",
        "## 短事件 Recall",
        "",
        "| 条件 | 方法 | 0–40 ms | 40–80 ms | 80–160 ms |",
        "|---|---|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        for method in ("W0", "B1", "Final"):
            row = by_key[(condition, method)]
            lines.append(
                f"| {LABELS[condition]} | {method} | "
                f"{_fmt(row['0_40ms_recall'])} | "
                f"{_fmt(row['40_80ms_recall'])} | "
                f"{_fmt(row['80_160ms_recall'])} |"
            )
    lines += [
        "",
        "## 音频完整性",
        "",
        "| 条件 | 长度全部保持 | 最大滞后校正 samples |",
        "|---|---:|---:|",
    ]
    for condition in CONDITIONS:
        report = audio[condition]
        lines.append(
            f"| {LABELS[condition]} | {report['all_lengths_preserved']} | "
            f"{report['max_abs_lag_corrected_samples']} |"
        )
    clean_w0 = by_key[("clean", "W0")]
    clean_b1 = by_key[("clean", "B1")]
    clean_final = by_key[("clean", "Final")]
    noise20_w0 = by_key[("noise20", "W0")]
    noise20_b1 = by_key[("noise20", "B1")]
    noise20_final = by_key[("noise20", "Final")]
    noise10_w0 = by_key[("noise10", "W0")]
    noise10_b1 = by_key[("noise10", "B1")]
    noise10_final = by_key[("noise10", "Final")]
    mp3_128_w0 = by_key[("mp3_128", "W0")]
    mp3_128_b1 = by_key[("mp3_128", "B1")]
    mp3_128_final = by_key[("mp3_128", "Final")]
    mp3_64_w0 = by_key[("mp3_64", "W0")]
    mp3_64_b1 = by_key[("mp3_64", "B1")]
    mp3_64_final = by_key[("mp3_64", "Final")]
    lines += [
        "",
        "MP3 条件在解码后使用互相关检测小范围时间偏移，校正回原始样本长度后再提取特征。"
        "标签没有移动、插值或重新分段。",
        "",
        "## 初步观察",
        "",
        f"- Clean：Final {_fmt(clean_final['event_f1'])} > B1 "
        f"{_fmt(clean_b1['event_f1'])} > W0 {_fmt(clean_w0['event_f1'])}。",
        f"- Noise 20 dB：Final {_fmt(noise20_final['event_f1'])} > B1 "
        f"{_fmt(noise20_b1['event_f1'])} > W0 {_fmt(noise20_w0['event_f1'])}；"
        "B1 路线仍保持优势，但三者都下降约 12 个百分点。",
        f"- Noise 10 dB 发生反转：W0 {_fmt(noise10_w0['event_f1'])} > Final "
        f"{_fmt(noise10_final['event_f1'])} > B1 {_fmt(noise10_b1['event_f1'])}；"
        f"B1 的 ΔF1 为 {_fmt(noise10_b1['delta_f1_vs_clean'])}，"
        f"退化幅度大于 W0 的 {_fmt(noise10_w0['delta_f1_vs_clean'])}。",
        f"- MP3 128 kbps：Final {_fmt(mp3_128_final['event_f1'])}、B1 "
        f"{_fmt(mp3_128_b1['event_f1'])}、W0 {_fmt(mp3_128_w0['event_f1'])}，"
        "该压缩条件下整体较稳定。",
        f"- MP3 64 kbps：W0 {_fmt(mp3_64_w0['event_f1'])}、B1 "
        f"{_fmt(mp3_64_b1['event_f1'])}、Final {_fmt(mp3_64_final['event_f1'])}，"
        "B1 略高于 W0，但 REBR 相对 B1 有小幅回退。",
        "- 噪声条件下三组 FPR 均明显上升，10 dB 时尤其严重；因此不能只看 F1，"
        "需要结合误报行为判断实际可用性。",
        "",
        "## 判读",
        "",
        "本实验只评价同一固定子集上的鲁棒性，不能替代完整 EVAL，也不能用于重新选择"
        " checkpoint 或阈值。B1+REBR 的训练预测来自同一检测器已经见过的 Train，仍属"
        " non-OOF；因此这里检验的是冻结后处理和检测器在扰动下的稳定性，不是外部泛化。",
        "",
    ]
    (output / "ROBUSTNESS_REPORT_ZH.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    save_json(
        output / "report_manifest.json",
        {
            "schema": "ps20_robustness_report_manifest_v1",
            "sample_audit_sha256": sha256(output / "sample" / "sample_audit.json"),
            "audio_audit_sha256": sha256(output / "condition_audio_audit.json"),
            "test_summary_sha256": sha256(output / "test_summary.json"),
            "report_sha256": sha256(output / "ROBUSTNESS_REPORT_ZH.md"),
        },
    )
    print(
        {
            "report": str(output / "ROBUSTNESS_REPORT_ZH.md"),
            "clean": {
                method: by_key[("clean", method)]["event_f1"]
                for method in ("W0", "B1", "Final")
            },
        },
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.output.resolve())


if __name__ == "__main__":
    main()
