"""
比較同一批樣本在 legacy（不傳 audio attention mask）與 mask 模式下的差異。

輸入必須是 run_cag_lite.py 產生的兩份 cag_detail.csv。程式會依 sample_key
配對，不依賴 CSV 行號，因此可安全比較中斷續跑或不同排序的結果。
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path


METRICS = [
    "output_ratio",
    "mer",
    "content_token_count",
    "silence_kl_mean",
    "silence_js_mean",
    "silence_target_logprob_drop_mean",
    "silence_top1_agreement",
    "shift_kl_mean",
    "shift_js_mean",
    "shift_target_logprob_drop_mean",
    "shift_top1_agreement",
    "noise_kl_mean",
    "noise_js_mean",
    "noise_target_logprob_drop_mean",
    "noise_top1_agreement",
    "cag_kl_mean",
    "cag_js_mean",
    "target_logprob_drop_mean",
    "top1_agreement_mean",
]


def parse_args():
    parser = argparse.ArgumentParser(description="CAG-lite attention-mask paired ablation")
    parser.add_argument("--legacy", required=True, help="legacy cag_detail.csv")
    parser.add_argument("--mask", required=True, help="mask cag_detail.csv")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--top_k", type=int, default=30)
    return parser.parse_args()


def read_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def usable_by_key(rows):
    output = {}
    duplicates = []
    for row in rows:
        key = row.get("sample_key", "")
        if not key or row.get("error", "").strip():
            continue
        if key in output:
            duplicates.append(key)
            continue
        output[key] = row
    if duplicates:
        raise RuntimeError(f"sample_key 重複，前 5 筆：{duplicates[:5]}")
    return output


def number(row, field):
    value = row.get(field, "")
    if value in (None, ""):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def boolean(row, field):
    value = str(row.get(field, "")).strip().lower()
    if value in {"true", "1", "yes"}:
        return True
    if value in {"false", "0", "no"}:
        return False
    return None


def pearson(xs, ys):
    if len(xs) < 2:
        return ""
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(ys)
    dx = [x - mean_x for x in xs]
    dy = [y - mean_y for y in ys]
    denom = math.sqrt(sum(v * v for v in dx) * sum(v * v for v in dy))
    if denom == 0:
        return ""
    return sum(x * y for x, y in zip(dx, dy)) / denom


def metric_summary(metric, pairs):
    xs = []
    ys = []
    for legacy, mask in pairs:
        x = number(legacy, metric)
        y = number(mask, metric)
        if x is None or y is None:
            continue
        xs.append(x)
        ys.append(y)
    if not xs:
        return {
            "metric": metric,
            "n_pairs": 0,
            "legacy_mean": "",
            "mask_mean": "",
            "mean_delta_mask_minus_legacy": "",
            "mean_abs_delta": "",
            "median_abs_delta": "",
            "max_abs_delta": "",
            "relative_mean_change_pct": "",
            "pearson_r": "",
        }
    deltas = [y - x for x, y in zip(xs, ys)]
    absolute = [abs(value) for value in deltas]
    legacy_mean = statistics.fmean(xs)
    mask_mean = statistics.fmean(ys)
    relative = "" if legacy_mean == 0 else (mask_mean - legacy_mean) / abs(legacy_mean) * 100.0
    return {
        "metric": metric,
        "n_pairs": len(xs),
        "legacy_mean": legacy_mean,
        "mask_mean": mask_mean,
        "mean_delta_mask_minus_legacy": statistics.fmean(deltas),
        "mean_abs_delta": statistics.fmean(absolute),
        "median_abs_delta": statistics.median(absolute),
        "max_abs_delta": max(absolute),
        "relative_mean_change_pct": relative,
        "pearson_r": pearson(xs, ys),
    }


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    legacy_rows = read_rows(Path(args.legacy))
    mask_rows = read_rows(Path(args.mask))
    legacy = usable_by_key(legacy_rows)
    mask = usable_by_key(mask_rows)
    shared_keys = sorted(set(legacy) & set(mask))
    if not shared_keys:
        raise RuntimeError("兩份 detail CSV 沒有可配對的 sample_key")
    pairs = [(legacy[key], mask[key]) for key in shared_keys]

    metric_rows = [metric_summary(metric, pairs) for metric in METRICS]
    metric_path = output_dir / "attention_mask_metric_changes.csv"
    with metric_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)

    exact_text = sum(a.get("output_text", "") == b.get("output_text", "") for a, b in pairs)
    exact_chars = sum(a.get("output_chars", "") == b.get("output_chars", "") for a, b in pairs)
    label_pairs = [
        (boolean(a, "current_is_hallucination"), boolean(b, "current_is_hallucination"))
        for a, b in pairs
    ]
    label_pairs = [(a, b) for a, b in label_pairs if a is not None and b is not None]
    both_true = sum(a and b for a, b in label_pairs)
    both_false = sum((not a) and (not b) for a, b in label_pairs)
    legacy_only = sum(a and (not b) for a, b in label_pairs)
    mask_only = sum((not a) and b for a, b in label_pairs)

    largest = []
    for key in shared_keys:
        a = legacy[key]
        b = mask[key]
        old = number(a, "cag_kl_mean")
        new = number(b, "cag_kl_mean")
        if old is None or new is None:
            continue
        largest.append({
            "sample_key": key,
            "package_file": a.get("package_file", ""),
            "legacy_output_text": a.get("output_text", ""),
            "mask_output_text": b.get("output_text", ""),
            "output_text_same": a.get("output_text", "") == b.get("output_text", ""),
            "legacy_is_hallucination": a.get("current_is_hallucination", ""),
            "mask_is_hallucination": b.get("current_is_hallucination", ""),
            "legacy_cag_kl": old,
            "mask_cag_kl": new,
            "abs_cag_kl_change": abs(new - old),
            "legacy_cag_js": a.get("cag_js_mean", ""),
            "mask_cag_js": b.get("cag_js_mean", ""),
            "legacy_top1_agreement": a.get("top1_agreement_mean", ""),
            "mask_top1_agreement": b.get("top1_agreement_mean", ""),
        })
    largest.sort(key=lambda row: row["abs_cag_kl_change"], reverse=True)
    largest_path = output_dir / "largest_attention_mask_changes.csv"
    if largest:
        with largest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(largest[0]))
            writer.writeheader()
            writer.writerows(largest[: max(args.top_k, 1)])

    metric_lookup = {row["metric"]: row for row in metric_rows}
    report = output_dir / "attention_mask_ablation_report.txt"
    with report.open("w", encoding="utf-8") as handle:
        handle.write("CAG-lite attention-mask paired ablation\n")
        handle.write("=" * 72 + "\n")
        handle.write(f"Legacy usable rows      : {len(legacy)}\n")
        handle.write(f"Mask usable rows        : {len(mask)}\n")
        handle.write(f"Paired rows             : {len(pairs)}\n")
        handle.write(f"Exact output-text match : {exact_text}/{len(pairs)} ({exact_text / len(pairs):.4%})\n")
        handle.write(f"Exact output-char match : {exact_chars}/{len(pairs)} ({exact_chars / len(pairs):.4%})\n")
        handle.write("\nHallucination label transition\n")
        handle.write(f"  both true             : {both_true}\n")
        handle.write(f"  both false            : {both_false}\n")
        handle.write(f"  legacy true, mask false: {legacy_only}\n")
        handle.write(f"  legacy false, mask true: {mask_only}\n")
        handle.write("\nSelected metric means (legacy -> mask)\n")
        for metric in [
            "cag_kl_mean",
            "cag_js_mean",
            "target_logprob_drop_mean",
            "top1_agreement_mean",
            "mer",
        ]:
            row = metric_lookup[metric]
            handle.write(
                f"  {metric:<30} {row['legacy_mean']} -> {row['mask_mean']} "
                f"(relative {row['relative_mean_change_pct']}%)\n"
            )
        handle.write("\nInterpretation guardrail\n")
        handle.write("- 這是 paired ablation：只用相同 sample_key 比較。\n")
        handle.write("- 是否穩定需同時看輸出一致率、CAG 特徵變化與 detector 指標。\n")
        handle.write("- 不要只因平均值相近就忽略少數變化很大的樣本。\n")

    print(f"Metrics : {metric_path}")
    print(f"Largest : {largest_path}")
    print(f"Report  : {report}")


if __name__ == "__main__":
    main()
