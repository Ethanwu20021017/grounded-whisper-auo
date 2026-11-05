"""Analyze token grounding before/after reference-guided hallucination onsets."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


DEFAULT_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--paired_root",
        default="token_grounding_results/paired12",
    )
    parser.add_argument(
        "--labels",
        default=(
            "token_grounding_results/paired12/analysis/"
            "hallucination_onset_labels.csv"
        ),
    )
    parser.add_argument(
        "--test3_detail",
        default="cag_results/cag_attention_mask_test3_full/cag_detail.csv",
    )
    parser.add_argument(
        "--output_dir",
        default="token_grounding_results/paired12/onset_analysis",
    )
    parser.add_argument("--model", default="openai/whisper-small")
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    return parser.parse_args()


def read_csv(path, encoding="utf-8-sig"):
    with Path(path).open(newline="", encoding=encoding) as f:
        return list(csv.DictReader(f))


def to_float(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def mean(values):
    values = [value for value in values if value is not None]
    return statistics.fmean(values) if values else None


def median(values):
    values = [value for value in values if value is not None]
    return statistics.median(values) if values else None


def segment_metrics(rows):
    if not rows:
        return {
            "token_count": 0,
            "mean_logprob": None,
            "mean_probability": None,
            "mean_entropy": None,
            "mean_max_attention": None,
            "expected_span_s": None,
            "peak_span_s": None,
            "expected_progress_per_token": None,
            "expected_backward_jump_rate": None,
        }

    logprobs = [to_float(row["token_logprob"]) for row in rows]
    probabilities = [to_float(row["token_probability"]) for row in rows]
    entropies = [to_float(row["attention_entropy_norm"]) for row in rows]
    max_attentions = [to_float(row["max_attention"]) for row in rows]
    expected = [to_float(row["expected_time_s"]) for row in rows]
    peaks = [to_float(row["peak_time_s"]) for row in rows]
    deltas = [
        expected[index] - expected[index - 1]
        for index in range(1, len(expected))
    ]

    expected_span = max(expected) - min(expected)
    peak_span = max(peaks) - min(peaks)
    return {
        "token_count": len(rows),
        "mean_logprob": mean(logprobs),
        "mean_probability": mean(probabilities),
        "mean_entropy": mean(entropies),
        "mean_max_attention": mean(max_attentions),
        "expected_span_s": expected_span,
        "peak_span_s": peak_span,
        "expected_progress_per_token": (
            expected_span / max(len(rows) - 1, 1)
        ),
        "expected_backward_jump_rate": (
            sum(delta < -0.20 for delta in deltas) / len(deltas)
            if deltas
            else 0.0
        ),
    }


def add_prefixed(target, prefix, metrics):
    for key, value in metrics.items():
        target[f"{prefix}_{key}"] = value


def fmt(value, digits=4):
    if value is None or value == "":
        return "NA"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.{digits}f}"


def save_case_plot(output_path, stem, rows, onset, repeat_onset):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    indices = list(range(len(rows)))
    logprobs = [to_float(row["token_logprob"]) for row in rows]
    expected = [to_float(row["expected_time_s"]) for row in rows]
    peaks = [to_float(row["peak_time_s"]) for row in rows]
    entropies = [to_float(row["attention_entropy_norm"]) for row in rows]
    max_attentions = [to_float(row["max_attention"]) for row in rows]

    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True)
    axes[0].plot(indices, logprobs, color="#245b8a")
    axes[0].set_ylabel("Token log probability")
    axes[1].plot(indices, peaks, label="Raw peak", alpha=0.7)
    axes[1].plot(indices, expected, label="Expected time", alpha=0.8)
    axes[1].set_ylabel("Audio time (s)")
    axes[1].legend()
    axes[2].plot(indices, entropies, color="#8f4a76")
    axes[2].set_ylabel("Attention entropy")
    axes[2].set_ylim(0, 1.05)
    axes[3].plot(indices, max_attentions, color="#b26413")
    axes[3].set_ylabel("Max attention")
    axes[3].set_xlabel("Generated content token index")

    for ax in axes:
        ax.axvline(
            onset,
            color="#d62728",
            linestyle="--",
            linewidth=1.5,
            label="Hallucination onset",
        )
        if repeat_onset != onset:
            ax.axvline(
                repeat_onset,
                color="#ff9f1c",
                linestyle=":",
                linewidth=1.3,
                label="Repeat onset",
            )
        ax.grid(alpha=0.22)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        axes[0].legend(handles, labels, loc="best")
    fig.suptitle(f"Reference-guided onset analysis: {stem}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_group_plot(results, output_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [
        ("expected_progress_per_token", "Expected-time progress / token"),
        ("mean_entropy", "Attention entropy"),
        ("mean_max_attention", "Maximum attention"),
        ("mean_probability", "Token probability"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (metric, title) in zip(axes.flat, metrics):
        clean_values = [row[f"clean_{metric}"] for row in results]
        post_values = [row[f"post_{metric}"] for row in results]
        for clean, post in zip(clean_values, post_values):
            ax.plot([0, 1], [clean, post], color="#91a8b8", alpha=0.65)
            ax.scatter(0, clean, color="#27845d", s=30, zorder=3)
            ax.scatter(1, post, color="#b44b42", s=30, zorder=3)
        ax.set_xticks([0, 1], ["Paired clean", "Hallucination region"])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Grounding before suppression: paired clean vs hallucination region")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    paired_root = Path(args.paired_root)
    labels_path = Path(args.labels)
    output_dir = Path(args.output_dir)
    plot_dir = output_dir / "cases"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoProcessor

    processor_kwargs = {}
    if args.revision:
        processor_kwargs["revision"] = args.revision
    tokenizer = AutoProcessor.from_pretrained(
        args.model, **processor_kwargs
    ).tokenizer

    labels = read_csv(labels_path)
    if len(labels) != 12:
        raise RuntimeError(f"預期 12 筆 onset labels，實際為 {len(labels)}")

    detail_rows = read_csv(args.test3_detail, encoding="utf-8")
    detail_by_stem = {
        row["stem"]: row
        for row in detail_rows
        if not row.get("error", "").strip()
    }

    results = []
    for label in labels:
        stem = label["stem"]
        onset = int(label["hallucination_onset_token"])
        repeat_onset = int(label["repeat_onset_token"])
        clean_dir = paired_root / "test1_clean" / stem
        hall_dir = paired_root / "test3_hall" / stem
        clean_rows = read_csv(clean_dir / "token_metrics.csv")
        hall_rows = read_csv(hall_dir / "token_metrics.csv")
        hall_metadata = json.loads(
            (hall_dir / "metadata.json").read_text(encoding="utf-8")
        )
        if not 0 <= onset < len(hall_rows):
            raise RuntimeError(
                f"{stem}: onset={onset} 超出 token 數 {len(hall_rows)}"
            )

        token_ids = [int(row["token_id"]) for row in hall_rows]
        retained_ids = token_ids[:onset]
        retained_text = tokenizer.decode(
            retained_ids, skip_special_tokens=True
        ).strip()
        hallucination_text = tokenizer.decode(
            token_ids[onset:], skip_special_tokens=True
        ).strip()

        result = {
            "stem": stem,
            "hallucination_onset_token": onset,
            "last_supported_token": int(label["last_supported_token"]),
            "repeat_onset_token": repeat_onset,
            "confidence": label["confidence"],
            "annotation_basis": label["annotation_basis"],
            "annotation_note": label["note"],
            "audio_duration_s": hall_metadata["audio_duration_s"],
            "total_hall_tokens": len(hall_rows),
            "retained_token_fraction": onset / len(hall_rows),
            "removed_token_fraction": (len(hall_rows) - onset) / len(hall_rows),
            "reference_text": detail_by_stem[stem]["gt_text"],
            "full_output_text": hall_metadata["output_text"],
            "retained_text": retained_text,
            "hallucination_region_text": hallucination_text[:240],
        }
        add_prefixed(result, "clean", segment_metrics(clean_rows))
        add_prefixed(result, "pre", segment_metrics(hall_rows[:onset]))
        add_prefixed(result, "post", segment_metrics(hall_rows[onset:]))
        results.append(result)

        save_case_plot(
            plot_dir / f"{stem}.png",
            stem,
            hall_rows,
            onset,
            repeat_onset,
        )

    summary_path = output_dir / "onset_pre_post_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    metric_names = [
        "expected_progress_per_token",
        "mean_entropy",
        "mean_max_attention",
        "mean_probability",
        "expected_backward_jump_rate",
    ]
    report_path = output_dir / "onset_pre_post_report.txt"
    with report_path.open("w", encoding="utf-8") as f:
        f.write("Reference-guided hallucination onset analysis\n")
        f.write("=" * 92 + "\n")
        f.write(f"Cases: {len(results)}\n")
        f.write(
            "Onset confidence: "
            f"high={sum(row['confidence'] == 'high' for row in results)}, "
            f"medium={sum(row['confidence'] == 'medium' for row in results)}\n"
        )
        f.write(
            "Onset at token 0: "
            f"{sum(row['hallucination_onset_token'] == 0 for row in results)}/12\n"
        )
        f.write(
            "Mean retained token fraction: "
            f"{mean([row['retained_token_fraction'] for row in results]):.4f}\n"
        )
        f.write(
            "Mean removed token fraction: "
            f"{mean([row['removed_token_fraction'] for row in results]):.4f}\n\n"
        )

        f.write("Group metrics: paired clean vs labelled hallucination region\n")
        f.write("-" * 92 + "\n")
        for metric in metric_names:
            clean_values = [row[f"clean_{metric}"] for row in results]
            post_values = [row[f"post_{metric}"] for row in results]
            f.write(
                f"{metric:<36} "
                f"clean mean={fmt(mean(clean_values)):<9} "
                f"median={fmt(median(clean_values)):<9} | "
                f"post mean={fmt(mean(post_values)):<9} "
                f"median={fmt(median(post_values))}\n"
            )

        f.write("\nPaired direction checks\n")
        f.write("-" * 92 + "\n")
        f.write(
            "Post progress lower than clean: "
            f"{sum(row['post_expected_progress_per_token'] < row['clean_expected_progress_per_token'] for row in results)}/12\n"
        )
        f.write(
            "Post entropy higher than clean: "
            f"{sum(row['post_mean_entropy'] > row['clean_mean_entropy'] for row in results)}/12\n"
        )
        f.write(
            "Post max-attention lower than clean: "
            f"{sum(row['post_mean_max_attention'] < row['clean_mean_max_attention'] for row in results)}/12\n"
        )
        f.write(
            "Post confidence higher than clean: "
            f"{sum(row['post_mean_probability'] > row['clean_mean_probability'] for row in results)}/12\n"
        )

        f.write("\nPer-case onset labels and retained output\n")
        for index, row in enumerate(results, start=1):
            f.write("=" * 92 + "\n")
            f.write(f"[{index:02d}] {row['stem']}\n")
            f.write(
                f"Onset={row['hallucination_onset_token']} | "
                f"Last supported={row['last_supported_token']} | "
                f"Repeat onset={row['repeat_onset_token']} | "
                f"Confidence={row['confidence']}\n"
            )
            f.write(f"Reason: {row['annotation_note']}\n")
            f.write(f"Retained text: {row['retained_text']!r}\n")
            f.write(
                "Progress clean/post: "
                f"{fmt(row['clean_expected_progress_per_token'])} / "
                f"{fmt(row['post_expected_progress_per_token'])}\n"
            )
            f.write(
                "Entropy clean/post: "
                f"{fmt(row['clean_mean_entropy'])} / "
                f"{fmt(row['post_mean_entropy'])}\n"
            )
            f.write(
                "Max attention clean/post: "
                f"{fmt(row['clean_mean_max_attention'])} / "
                f"{fmt(row['post_mean_max_attention'])}\n"
            )
            f.write(
                "Probability clean/post: "
                f"{fmt(row['clean_mean_probability'])} / "
                f"{fmt(row['post_mean_probability'])}\n"
            )

        f.write("\nLimitations\n")
        f.write(
            "- Onsets are reference-guided operational labels, not human listening-based gold labels.\n"
        )
        f.write(
            "- Medium-confidence cases preserve a possibly audio-related but erroneous prefix.\n"
        )
        f.write(
            "- These 12 positives were selected by output_ratio > 2; thresholds are not yet validated.\n"
        )

    group_plot = output_dir / "onset_group_comparison.png"
    save_group_plot(results, group_plot)
    print(report_path.read_text(encoding="utf-8"))
    print("\nSummary CSV :", summary_path)
    print("Report      :", report_path)
    print("Group plot  :", group_plot)
    print("Case plots  :", plot_dir)


if __name__ == "__main__":
    main()
