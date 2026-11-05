"""比較 CAG-lite hallucination samples 與 normal-control samples。"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


METRICS = {
    "cag_kl_mean": "low",
    "cag_js_mean": "low",
    "target_logprob_drop_mean": "low",
    "top1_agreement_mean": "high",
    "silence_kl_mean": "low",
    "shift_kl_mean": "low",
    "noise_kl_mean": "low",
    "silence_js_mean": "low",
    "shift_js_mean": "low",
    "noise_js_mean": "low",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--positive", required=True, help="hallucination cag_detail.csv")
    parser.add_argument("--control", required=True, help="normal-control cag_detail.csv")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--label_column", default="analysis_label")
    return parser.parse_args()


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def average_ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average = (start + 1 + end) / 2.0
        for index in order[start:end]:
            ranks[index] = average
        start = end
    return ranks


def roc_auc(labels, scores):
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = average_ranks(scores)
    positive_rank_sum = sum(rank for rank, label in zip(ranks, labels) if label == 1)
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def average_precision(labels, scores):
    positives = sum(labels)
    if positives == 0:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    true_positives = 0
    precision_sum = 0.0
    for rank, index in enumerate(order, start=1):
        if labels[index] == 1:
            true_positives += 1
            precision_sum += true_positives / rank
    return precision_sum / positives


def best_f1(labels, scores):
    pairs = sorted(zip(scores, labels), reverse=True)
    positives = sum(labels)
    tp = fp = 0
    best = (0.0, float("inf"), 0.0, 0.0)
    index = 0
    while index < len(pairs):
        threshold = pairs[index][0]
        while index < len(pairs) and pairs[index][0] == threshold:
            if pairs[index][1] == 1:
                tp += 1
            else:
                fp += 1
            index += 1
        fn = positives - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best[0]:
            best = (f1, threshold, precision, recall)
    return best


def safe_float(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(args.positive) + read_rows(args.control)
    usable = [row for row in rows if not row.get("error")]
    report_rows = []
    plot_data = {}

    for metric, direction in METRICS.items():
        labels = []
        values = []
        for row in usable:
            value = safe_float(row.get(metric))
            label = safe_float(row.get(args.label_column))
            if value is None or label is None:
                continue
            labels.append(int(label))
            values.append(value)
        if not values or len(set(labels)) < 2:
            continue
        risk_scores = [-value if direction == "low" else value for value in values]
        auc = roc_auc(labels, risk_scores)
        auprc = average_precision(labels, risk_scores)
        f1, threshold, precision, recall = best_f1(labels, risk_scores)
        positives = [value for value, label in zip(values, labels) if label == 1]
        controls = [value for value, label in zip(values, labels) if label == 0]
        report_rows.append({
            "metric": metric,
            "hallucination_direction": direction,
            "n_positive": len(positives),
            "n_control": len(controls),
            "positive_mean": sum(positives) / len(positives),
            "control_mean": sum(controls) / len(controls),
            "AUROC": auc,
            "AUPRC": auprc,
            "best_F1_exploratory": f1,
            "risk_threshold": threshold,
            "precision": precision,
            "recall": recall,
        })
        plot_data[metric] = (positives, controls)

    metrics_path = output_dir / "cag_detection_metrics.csv"
    if report_rows:
        with metrics_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(report_rows[0].keys()))
            writer.writeheader()
            writer.writerows(report_rows)

    summary_path = output_dir / "comparison_summary.txt"
    positive_rows = [row for row in usable if row.get(args.label_column) == "1"]
    control_rows = [row for row in usable if row.get(args.label_column) == "0"]
    with summary_path.open("w", encoding="utf-8") as handle:
        handle.write("Grounded-Whisper CAG-lite exploratory comparison\n")
        handle.write("=" * 68 + "\n")
        handle.write(f"Usable positive rows: {len(positive_rows)}\n")
        handle.write(f"Usable control rows : {len(control_rows)}\n")
        handle.write(f"Label column        : {args.label_column}\n\n")
        handle.write("注意：此處 positive 為 manifest-selected hallucination conditions，\n")
        handle.write("control 為一般測試集；這不是人工 span-level hallucination ground truth。\n\n")
        for row in sorted(report_rows, key=lambda item: item["AUROC"], reverse=True):
            handle.write(
                f"{row['metric']:<34} AUROC={row['AUROC']:.4f} "
                f"AUPRC={row['AUPRC']:.4f} F1={row['best_F1_exploratory']:.4f}\n"
            )

    try:
        import matplotlib.pyplot as plt

        selected = [name for name in ["cag_kl_mean", "cag_js_mean", "target_logprob_drop_mean", "top1_agreement_mean"] if name in plot_data]
        if selected:
            fig, axes = plt.subplots(1, len(selected), figsize=(4.2 * len(selected), 4.6), squeeze=False)
            for axis, metric in zip(axes[0], selected):
                positives, controls = plot_data[metric]
                axis.boxplot([controls, positives], tick_labels=["Control", "Hallucination"], showfliers=False)
                axis.set_title(metric)
                axis.grid(axis="y", alpha=0.25)
            fig.suptitle("CAG-lite: normal controls vs hallucination conditions")
            fig.tight_layout()
            fig.savefig(output_dir / "cag_comparison_boxplots.png", dpi=180)
            plt.close(fig)
    except ImportError:
        print("WARNING: matplotlib 未安裝，已略過 boxplot；CSV 與文字結果仍已完成。")

    print(f"Metrics: {metrics_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()

