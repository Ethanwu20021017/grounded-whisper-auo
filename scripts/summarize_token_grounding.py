"""Summarize paired Test1-clean/Test3-hallucination token grounding results."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default="token_grounding_results/paired12",
    )
    parser.add_argument(
        "--output_dir",
        default="token_grounding_results/paired12/analysis",
    )
    return parser.parse_args()


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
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


def token_key(row):
    """Use token ID for equality; per-token text may be an incomplete UTF-8 byte."""
    return int(row["token_id"])


def longest_identical_run(tokens):
    if not tokens:
        return 0, None, None
    best_length = 1
    best_start = 0
    current_length = 1
    current_start = 0
    for index in range(1, len(tokens)):
        if tokens[index] == tokens[index - 1]:
            current_length += 1
        else:
            if current_length > best_length:
                best_length = current_length
                best_start = current_start
            current_length = 1
            current_start = index
    if current_length > best_length:
        best_length = current_length
        best_start = current_start
    return best_length, best_start, tokens[best_start]


def find_repeated_block(tokens, maximum_width=40):
    """Find earliest consecutive repeated token block; descriptive, not a label."""
    token_count = len(tokens)
    candidates = []
    for start in range(token_count):
        largest_width = min(maximum_width, (token_count - start) // 3)
        for width in range(1, largest_width + 1):
            block = tokens[start : start + width]
            repeats = 1
            cursor = start + width
            while (
                cursor + width <= token_count
                and tokens[cursor : cursor + width] == block
            ):
                repeats += 1
                cursor += width

            minimum_repeats = 8 if width == 1 else 5 if width == 2 else 3
            covered = repeats * width
            if repeats >= minimum_repeats and covered >= 8:
                candidates.append(
                    {
                        "start": start,
                        "width": width,
                        "repeats": repeats,
                        "covered": covered,
                        "block": block,
                    }
                )
    if not candidates:
        return None
    candidates.sort(
        key=lambda item: (
            item["start"],
            -item["covered"],
            item["width"],
        )
    )
    return candidates[0]


def linear_slope(values):
    count = len(values)
    if count < 2:
        return None
    x_mean = (count - 1) / 2.0
    y_mean = statistics.fmean(values)
    numerator = sum(
        (index - x_mean) * (value - y_mean)
        for index, value in enumerate(values)
    )
    denominator = sum(
        (index - x_mean) ** 2
        for index in range(count)
    )
    return numerator / denominator if denominator else 0.0


def summarize_sample(sample_dir):
    metadata = json.loads(
        (sample_dir / "metadata.json").read_text(encoding="utf-8")
    )
    rows = read_csv(sample_dir / "token_metrics.csv")
    token_ids = [token_key(row) for row in rows]
    logprobs = [to_float(row["token_logprob"]) for row in rows]
    probabilities = [to_float(row["token_probability"]) for row in rows]
    peak_times = [to_float(row["peak_time_s"]) for row in rows]
    expected_times = [to_float(row["expected_time_s"]) for row in rows]
    entropies = [to_float(row["attention_entropy_norm"]) for row in rows]
    max_attentions = [to_float(row["max_attention"]) for row in rows]

    count = len(rows)
    tail_size = min(30, count)
    tail_slice = slice(count - tail_size, count)
    longest_run, run_start, run_token_id = longest_identical_run(token_ids)
    repeat = find_repeated_block(token_ids)

    expected_deltas = [
        expected_times[index] - expected_times[index - 1]
        for index in range(1, count)
    ]
    backward_rate = (
        sum(delta < -0.20 for delta in expected_deltas) / len(expected_deltas)
        if expected_deltas
        else 0.0
    )

    duration = float(metadata["audio_duration_s"])
    tail_peak = peak_times[tail_slice]
    tail_expected = expected_times[tail_slice]

    repeat_peak_span = None
    repeat_expected_span = None
    repeat_entropy = None
    repeat_attention_stall = False
    if repeat is not None:
        start = repeat["start"]
        stop = min(count, start + max(12, repeat["width"] * 3))
        repeat_peak = peak_times[start:stop]
        repeat_expected = expected_times[start:stop]
        repeat_entropy_values = entropies[start:stop]
        if repeat_peak:
            repeat_peak_span = max(repeat_peak) - min(repeat_peak)
            repeat_expected_span = max(repeat_expected) - min(repeat_expected)
            repeat_entropy = mean(repeat_entropy_values)
            repeat_attention_stall = (
                repeat_peak_span <= 0.50
                and repeat_expected_span <= 1.00
            )

    return {
        "stem": metadata["stem"],
        "audio_duration_s": duration,
        "token_count": count,
        "output_text": metadata["output_text"],
        "baseline_exact_match": metadata["baseline_exact_match"],
        "longest_identical_run": longest_run,
        "longest_run_start": run_start,
        "longest_run_token_id": run_token_id,
        "repeat_detected": repeat is not None,
        "repeat_onset_token": repeat["start"] if repeat else None,
        "repeat_block_width": repeat["width"] if repeat else None,
        "repeat_count": repeat["repeats"] if repeat else None,
        "repeat_covered_tokens": repeat["covered"] if repeat else None,
        "repeat_block_token_ids": (
            " ".join(str(token_id) for token_id in repeat["block"])
            if repeat
            else ""
        ),
        "repeat_peak_span_s": repeat_peak_span,
        "repeat_expected_span_s": repeat_expected_span,
        "repeat_mean_entropy": repeat_entropy,
        "repeat_attention_stall": repeat_attention_stall,
        "mean_logprob": mean(logprobs),
        "tail_mean_logprob": mean(logprobs[tail_slice]),
        "tail_mean_probability": mean(probabilities[tail_slice]),
        "mean_entropy": mean(entropies),
        "tail_mean_entropy": mean(entropies[tail_slice]),
        "mean_max_attention": mean(max_attentions),
        "tail_mean_max_attention": mean(max_attentions[tail_slice]),
        "tail_peak_span_s": max(tail_peak) - min(tail_peak) if tail_peak else None,
        "tail_expected_span_s": (
            max(tail_expected) - min(tail_expected) if tail_expected else None
        ),
        "tail_expected_slope_per_token": linear_slope(tail_expected),
        "expected_backward_jump_rate": backward_rate,
        "maximum_expected_time_s": max(expected_times),
        "final_expected_time_s": expected_times[-1],
        "maximum_expected_coverage": max(expected_times) / max(duration, 1e-12),
        "final_expected_coverage": expected_times[-1] / max(duration, 1e-12),
        "expected_progress_per_token": (
            (max(expected_times) - min(expected_times)) / max(count - 1, 1)
        ),
        "first_30_token_ids": " | ".join(
            f"{index}:{token_id}"
            for index, token_id in enumerate(token_ids[:30])
        ),
        "output_prefix": metadata["output_text"][:180],
    }


def paired_rows(root):
    clean_root = root / "test1_clean"
    hall_root = root / "test3_hall"
    clean_dirs = {
        path.parent.name: path.parent
        for path in clean_root.glob("*/metadata.json")
    }
    hall_dirs = {
        path.parent.name: path.parent
        for path in hall_root.glob("*/metadata.json")
    }
    shared = sorted(set(clean_dirs) & set(hall_dirs))
    if len(shared) != 12:
        raise RuntimeError(f"預期 12 組配對，實際找到 {len(shared)} 組")

    pairs = []
    for stem in shared:
        clean = summarize_sample(clean_dirs[stem])
        hall = summarize_sample(hall_dirs[stem])
        row = {"stem": stem, "audio_duration_s": hall["audio_duration_s"]}
        for prefix, sample in [("clean", clean), ("hall", hall)]:
            for key, value in sample.items():
                if key not in {"stem", "audio_duration_s"}:
                    row[f"{prefix}_{key}"] = value
        pairs.append(row)
    return pairs


def save_comparison_plot(pairs, output_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [
        ("token_count", "Generated token count"),
        ("longest_identical_run", "Longest identical-token run"),
        ("maximum_expected_coverage", "Maximum expected-time coverage"),
        ("expected_progress_per_token", "Expected-time progress / token"),
        ("tail_mean_entropy", "Tail attention entropy"),
        ("tail_mean_probability", "Tail token probability"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (metric, title) in zip(axes.flat, metrics):
        for pair in pairs:
            clean = pair[f"clean_{metric}"]
            hall = pair[f"hall_{metric}"]
            ax.plot([0, 1], [clean, hall], color="#8aa5ba", alpha=0.65)
            ax.scatter([0], [clean], color="#27845d", s=28, zorder=3)
            ax.scatter([1], [hall], color="#b44b42", s=28, zorder=3)
        ax.set_xticks([0, 1], ["Test1 clean", "Test3 hallucination"])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Paired token-audio grounding comparison (n=12)", fontsize=15)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def fmt(value, digits=4):
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, str)):
        return str(value)
    return f"{value:.{digits}f}"


def main():
    args = parse_args()
    root = Path(args.root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs = paired_rows(root)

    csv_path = output_dir / "paired_grounding_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(pairs[0].keys()))
        writer.writeheader()
        writer.writerows(pairs)

    metric_names = [
        "token_count",
        "longest_identical_run",
        "maximum_expected_coverage",
        "final_expected_coverage",
        "expected_progress_per_token",
        "tail_mean_entropy",
        "tail_mean_probability",
        "tail_mean_max_attention",
        "tail_peak_span_s",
        "tail_expected_span_s",
    ]

    report_path = output_dir / "paired_grounding_report.txt"
    with report_path.open("w", encoding="utf-8") as f:
        f.write("Test1 clean vs Test3 noise-induced hallucination\n")
        f.write("Paired token-audio grounding summary\n")
        f.write("=" * 88 + "\n")
        f.write(f"Paired samples: {len(pairs)}\n")
        f.write(
            "Exact reproduction: "
            f"{sum(pair['clean_baseline_exact_match'] and pair['hall_baseline_exact_match'] for pair in pairs)}"
            f"/{len(pairs)} pairs\n"
        )
        f.write(
            "Repeated block detected: "
            f"clean={sum(pair['clean_repeat_detected'] for pair in pairs)}/{len(pairs)}, "
            f"hall={sum(pair['hall_repeat_detected'] for pair in pairs)}/{len(pairs)}\n"
        )
        f.write(
            "Repeat + local attention stall: "
            f"clean={sum(pair['clean_repeat_attention_stall'] for pair in pairs)}/{len(pairs)}, "
            f"hall={sum(pair['hall_repeat_attention_stall'] for pair in pairs)}/{len(pairs)}\n\n"
        )

        f.write("Group-level paired descriptive statistics\n")
        f.write("-" * 88 + "\n")
        for metric in metric_names:
            clean_values = [pair[f"clean_{metric}"] for pair in pairs]
            hall_values = [pair[f"hall_{metric}"] for pair in pairs]
            f.write(
                f"{metric:<34} "
                f"clean mean={fmt(mean(clean_values)):<10} "
                f"median={fmt(median(clean_values)):<10} | "
                f"hall mean={fmt(mean(hall_values)):<10} "
                f"median={fmt(median(hall_values))}\n"
            )

        f.write("\nPer-pair loop evidence\n")
        for index, pair in enumerate(pairs, start=1):
            f.write("=" * 88 + "\n")
            f.write(f"[{index:02d}] {pair['stem']}\n")
            f.write(
                "Token count: "
                f"clean={pair['clean_token_count']} | hall={pair['hall_token_count']}\n"
            )
            f.write(
                "Longest identical run: "
                f"clean={pair['clean_longest_identical_run']} | "
                f"hall={pair['hall_longest_identical_run']} "
                f"(token_id={pair['hall_longest_run_token_id']}, "
                f"start={pair['hall_longest_run_start']})\n"
            )
            f.write(
                "Repeated block: "
                f"onset={fmt(pair['hall_repeat_onset_token'])}, "
                f"width={fmt(pair['hall_repeat_block_width'])}, "
                f"repeats={fmt(pair['hall_repeat_count'])}, "
                f"block_token_ids={pair['hall_repeat_block_token_ids']!r}\n"
            )
            f.write(
                "Repeat-region attention: "
                f"peak span={fmt(pair['hall_repeat_peak_span_s'])}s, "
                f"expected span={fmt(pair['hall_repeat_expected_span_s'])}s, "
                f"entropy={fmt(pair['hall_repeat_mean_entropy'])}, "
                f"stall={pair['hall_repeat_attention_stall']}\n"
            )
            f.write(
                "Maximum expected coverage: "
                f"clean={fmt(pair['clean_maximum_expected_coverage'])} | "
                f"hall={fmt(pair['hall_maximum_expected_coverage'])}\n"
            )
            f.write(
                "Tail mean probability: "
                f"clean={fmt(pair['clean_tail_mean_probability'])} | "
                f"hall={fmt(pair['hall_tail_mean_probability'])}\n"
            )
            f.write("Hallucination output prefix:\n")
            f.write(pair["hall_output_prefix"] + "\n")

        f.write("\nInterpretation guardrail\n")
        f.write(
            "- repeat_onset_token 是循環開始，不一定等於語意幻覺最早起點。\n"
        )
        f.write(
            "- Global DTW 強制單調覆蓋音訊，停滯判定使用 raw peak 與 expected time。\n"
        )
        f.write(
            "- 本報告是 12 組配對描述性分析，門檻尚未在獨立資料上驗證。\n"
        )

    plot_path = output_dir / "paired_grounding_comparison.png"
    save_comparison_plot(pairs, plot_path)

    print(report_path.read_text(encoding="utf-8"))
    print("\nCSV  ：", csv_path)
    print("Report：", report_path)
    print("Plot  ：", plot_path)


if __name__ == "__main__":
    main()
