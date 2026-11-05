"""稽核重新推論結果是否重現 manifest 中可取得的 baseline 統計。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


RATIO_THRESHOLD = 2.0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--detail", required=True, help="hallucination_detail.csv")
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def summarize(rows):
    success = [row for row in rows if not row.get("error")]
    comparable = []
    for row in success:
        original = as_float(row.get("baseline_output_chars"))
        current = as_float(row.get("output_chars"))
        original_ratio = as_float(row.get("baseline_ratio"))
        current_ratio = as_float(row.get("output_ratio"))
        if None not in (original, current, original_ratio, current_ratio):
            comparable.append((row, original, current, original_ratio, current_ratio))

    exact_chars = sum(original == current for _, original, current, _, _ in comparable)
    within_5pct = sum(abs(current - original) / max(original, 1.0) <= 0.05 for _, original, current, _, _ in comparable)
    label_agreement = sum(
        (original_ratio > RATIO_THRESHOLD) == (current_ratio > RATIO_THRESHOLD)
        for _, _, _, original_ratio, current_ratio in comparable
    )
    current_hallucinations = sum(current_ratio > RATIO_THRESHOLD for _, _, _, _, current_ratio in comparable)
    original_hallucinations = sum(original_ratio > RATIO_THRESHOLD for _, _, _, original_ratio, _ in comparable)
    mean_abs_char_diff = (
        sum(abs(current - original) for _, original, current, _, _ in comparable) / len(comparable)
        if comparable else 0.0
    )
    return {
        "rows": len(rows),
        "success": len(success),
        "errors": len(rows) - len(success),
        "comparable": len(comparable),
        "original_hallucinations": original_hallucinations,
        "current_hallucinations": current_hallucinations,
        "exact_chars": exact_chars,
        "within_5pct": within_5pct,
        "label_agreement": label_agreement,
        "mean_abs_char_diff": mean_abs_char_diff,
        "comparable_rows": comparable,
    }


def rate(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def main():
    args = parse_args()
    rows = read_rows(args.detail)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    overall = summarize(rows)

    sources = sorted({row.get("dataset_source", "unknown") for row in rows})
    group_rows = []
    for source in ["all"] + sources:
        selected = rows if source == "all" else [row for row in rows if row.get("dataset_source") == source]
        stats = summarize(selected)
        group_rows.append({
            "dataset_source": source,
            "rows": stats["rows"],
            "success": stats["success"],
            "errors": stats["errors"],
            "original_hallucination_rate": rate(stats["original_hallucinations"], stats["comparable"]),
            "current_hallucination_rate": rate(stats["current_hallucinations"], stats["comparable"]),
            "label_agreement_rate": rate(stats["label_agreement"], stats["comparable"]),
            "exact_output_chars_rate": rate(stats["exact_chars"], stats["comparable"]),
            "within_5pct_output_chars_rate": rate(stats["within_5pct"], stats["comparable"]),
            "mean_abs_output_chars_difference": stats["mean_abs_char_diff"],
        })

    summary_csv = output_dir / "baseline_reproduction_audit.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(group_rows[0].keys()))
        writer.writeheader()
        writer.writerows(group_rows)

    mismatch_rows = []
    for row, original, current, original_ratio, current_ratio in overall["comparable_rows"]:
        mismatch_rows.append({
            "package_file": row.get("package_file", ""),
            "dataset_source": row.get("dataset_source", ""),
            "manifest_output_chars": original,
            "current_output_chars": current,
            "absolute_difference": abs(current - original),
            "manifest_ratio": original_ratio,
            "current_ratio": current_ratio,
            "manifest_is_hallucination": original_ratio > RATIO_THRESHOLD,
            "current_is_hallucination": current_ratio > RATIO_THRESHOLD,
            "current_output_text": row.get("output_text", ""),
        })
    mismatch_rows.sort(key=lambda item: item["absolute_difference"], reverse=True)
    mismatch_csv = output_dir / "largest_output_length_mismatches.csv"
    if mismatch_rows:
        with mismatch_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(mismatch_rows[0].keys()))
            writer.writeheader()
            writer.writerows(mismatch_rows[:100])

    report = output_dir / "baseline_reproduction_audit.txt"
    all_row = group_rows[0]
    with report.open("w", encoding="utf-8") as handle:
        handle.write("Whisper-small baseline reproduction audit\n")
        handle.write("=" * 64 + "\n")
        handle.write(f"Rows                         : {all_row['rows']}\n")
        handle.write(f"Successful inference         : {all_row['success']}\n")
        handle.write(f"Errors                       : {all_row['errors']}\n")
        handle.write(f"Manifest hallucination rate  : {all_row['original_hallucination_rate']:.4%}\n")
        handle.write(f"Current hallucination rate   : {all_row['current_hallucination_rate']:.4%}\n")
        handle.write(f"Label agreement              : {all_row['label_agreement_rate']:.4%}\n")
        handle.write(f"Exact output-char agreement  : {all_row['exact_output_chars_rate']:.4%}\n")
        handle.write(f"Within 5% output-char length : {all_row['within_5pct_output_chars_rate']:.4%}\n")
        handle.write(f"Mean absolute char difference: {all_row['mean_abs_output_chars_difference']:.4f}\n\n")
        handle.write("Interpretation\n")
        handle.write("- Manifest 沒有保存原始 baseline output_text，因此無法驗證逐字完全一致。\n")
        handle.write("- output_chars 完全一致只能視為最強的現有重現證據，不代表文字內容必然相同。\n")
        handle.write("- 若差異明顯，先檢查 Transformers/model revision、forced tokens 與音檔版本。\n")

    print(f"Audit CSV : {summary_csv}")
    print(f"Mismatch  : {mismatch_csv}")
    print(f"Report    : {report}")


if __name__ == "__main__":
    main()

