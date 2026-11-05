"""Minimal four-way comparison for Grounded-Whisper phase-2 validation.

The script keeps ``run_evidence_stop.py`` unchanged and compares:

1. baseline greedy decoding;
2. constrained decoding (no-repeat trigram + repetition penalty 1.15);
3. baseline decoding followed by evidence-gated exact-loop truncation;
4. constrained decoding followed by the same evidence-stop rule.

Evidence thresholds are frozen from the paired Test1 clean token files.  The
evidence operation is post-hoc truncation after full generation, not yet an
online, compute-saving stopping criterion.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PACKAGE_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import run_evidence_stop as core


VARIANT_ORDER = [
    "baseline",
    "constrained",
    "evidence_stop",
    "constrained_evidence_stop",
]

CONSTRAINED_KWARGS = {
    "no_repeat_ngram_size": 3,
    "repetition_penalty": 1.15,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Baseline / Constrained / Evidence Stop / Combined comparison"
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--model", default=core.DEFAULT_MODEL)
    parser.add_argument("--revision", default=core.DEFAULT_REVISION)
    parser.add_argument("--detail_csv", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument(
        "--output_dir",
        default=str(PACKAGE_DIR / "evidence_stop_results"),
    )
    parser.add_argument("--stem", default=None)
    parser.add_argument(
        "--label",
        choices=["all", "hallucination", "normal"],
        default="all",
    )
    parser.add_argument(
        "--selection",
        choices=["random", "highest_ratio"],
        default="random",
    )
    parser.add_argument("--sample_size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument(
        "--clean_calibration_dir",
        default=str(
            PACKAGE_DIR
            / "token_grounding_results"
            / "paired12"
            / "test1_clean"
        ),
    )
    parser.add_argument("--window_size", type=int, default=8)
    parser.add_argument("--consecutive_windows", type=int, default=4)
    parser.add_argument("--minimum_tokens", type=int, default=12)
    parser.add_argument("--max_loop_ngram", type=int, default=24)
    parser.add_argument("--evidence_loop_max_gap", type=int, default=64)
    return parser.parse_args()


def analyze_sequence(
    *,
    model,
    sequences,
    features,
    feature_attention_mask,
    tokenizer,
    timestamp_begin,
    special_ids,
    thresholds,
    args,
    torch,
    np,
):
    """Return raw text, evidence diagnostics, and post-hoc stopped text."""
    raw_text = tokenizer.decode(
        sequences[0].tolist(),
        skip_special_tokens=True,
    ).strip()

    start = time.perf_counter()
    grounding = core.extract_grounding(
        model,
        sequences,
        features,
        feature_attention_mask,
        tokenizer,
        timestamp_begin,
        special_ids,
        torch,
        np,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    grounding_runtime = time.perf_counter() - start

    evidence = core.detect_evidence_risk(
        grounding["token_rows"],
        thresholds,
        args.window_size,
        args.consecutive_windows,
        args.minimum_tokens,
    )
    loop = core.detect_exact_loop(
        grounding["content_token_ids"],
        args.max_loop_ngram,
    )

    gap = None
    triggered = False
    rollback_token = None
    decision_token = None
    stopped_text = raw_text
    stopped_tokens = len(grounding["content_token_ids"])

    if evidence is not None and loop is not None:
        gap = abs(evidence["decision_token"] - loop["decision_token"])
        triggered = gap <= args.evidence_loop_max_gap

    if triggered:
        rollback_token = loop["onset_token"]
        decision_token = max(
            evidence["decision_token"],
            loop["decision_token"],
        )
        truncated = core.truncate_at_content_onset(
            sequences,
            grounding["content_positions"],
            rollback_token,
        )
        stopped_text = tokenizer.decode(
            truncated[0].tolist(),
            skip_special_tokens=True,
        ).strip()
        stopped_tokens = rollback_token

    return {
        "raw_text": raw_text,
        "stopped_text": stopped_text,
        "evidence": evidence,
        "loop": loop,
        "gap": gap,
        "triggered": triggered,
        "rollback_token": rollback_token,
        "decision_token": decision_token,
        "content_tokens_raw": len(grounding["content_token_ids"]),
        "content_tokens_stopped": stopped_tokens,
        "grounding_runtime_s": grounding_runtime,
        "alignment_heads": ",".join(grounding["selected_heads"]),
    }


def mean(rows, field):
    return statistics.fmean(float(row[field]) for row in rows) if rows else ""


def write_summary(detail_rows, output_path):
    fields = [
        "variant",
        "selected",
        "changed_outputs",
        "hallucinations_before",
        "hallucinations_after",
        "hallucination_reduction",
        "mean_mer_before",
        "mean_mer_after",
        "mean_mer_change",
        "substitution_rate_after",
        "deletion_rate_after",
        "insertion_rate_after",
        "mean_output_ratio_before",
        "mean_output_ratio_after",
        "evidence_detected",
        "loop_detected",
        "evidence_stop_triggered",
        "errors",
    ]
    summary_rows = []

    for variant in VARIANT_ORDER:
        selected = [row for row in detail_rows if row["variant"] == variant]
        successful = [row for row in selected if not row["error"]]
        total_units = sum(int(row["ref_units_after"]) for row in successful)
        before_hall = sum(
            core.to_bool(row["is_hallucination_before"]) for row in successful
        )
        after_hall = sum(
            core.to_bool(row["is_hallucination_after"]) for row in successful
        )
        summary_rows.append(
            {
                "variant": variant,
                "selected": len(selected),
                "changed_outputs": sum(
                    core.to_bool(row["output_changed"]) for row in successful
                ),
                "hallucinations_before": before_hall,
                "hallucinations_after": after_hall,
                "hallucination_reduction": before_hall - after_hall,
                "mean_mer_before": mean(successful, "mer_before"),
                "mean_mer_after": mean(successful, "mer_after"),
                "mean_mer_change": (
                    mean(successful, "mer_after") - mean(successful, "mer_before")
                    if successful else ""
                ),
                "substitution_rate_after": (
                    sum(int(row["substitutions_after"]) for row in successful)
                    / total_units
                    if total_units else ""
                ),
                "deletion_rate_after": (
                    sum(int(row["deletions_after"]) for row in successful)
                    / total_units
                    if total_units else ""
                ),
                "insertion_rate_after": (
                    sum(int(row["insertions_after"]) for row in successful)
                    / total_units
                    if total_units else ""
                ),
                "mean_output_ratio_before": mean(successful, "output_ratio_before"),
                "mean_output_ratio_after": mean(successful, "output_ratio_after"),
                "evidence_detected": sum(
                    core.to_bool(row["evidence_detected"]) for row in successful
                ),
                "loop_detected": sum(
                    core.to_bool(row["loop_detected"]) for row in successful
                ),
                "evidence_stop_triggered": sum(
                    core.to_bool(row["evidence_stop_triggered"])
                    for row in successful
                ),
                "errors": len(selected) - len(successful),
            }
        )

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import jiwer
    import numpy as np
    import torch
    import torchaudio
    import transformers
    from tqdm import tqdm
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    sys.path.insert(0, str(SCRIPTS_DIR))
    from calculate_mer import normalize_text, _syn_normalize

    source_path = core.resolve_path(args.detail_csv)
    source_rows = core.choose_rows(core.read_csv(source_path), args)
    if not source_rows:
        raise RuntimeError("No rows selected")

    output_dir = core.resolve_path(args.output_dir) / args.tag
    output_dir.mkdir(parents=True, exist_ok=False)
    detail_path = output_dir / "comparison_detail.csv"
    summary_path = output_dir / "comparison_summary.csv"
    metadata_path = output_dir / "metadata.json"

    calibration = core.calibrate_thresholds(
        core.resolve_path(args.clean_calibration_dir),
        args.window_size,
        np,
    )
    thresholds = {
        key: calibration[key]
        for key in (
            "audio_span_threshold",
            "entropy_threshold",
            "max_attention_threshold",
        )
    }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    load_kwargs = {"torch_dtype": dtype}
    processor_kwargs = {}
    if args.revision:
        load_kwargs["revision"] = args.revision
        processor_kwargs["revision"] = args.revision

    print(f"Device       : {device} (CUDA_VISIBLE_DEVICES={args.gpu})")
    print(f"Model        : {args.model} revision={args.revision}")
    print(f"Selected     : {len(source_rows)}")
    print(f"Output       : {output_dir}")
    print(f"Thresholds   : {thresholds}")
    print(f"Constrained  : {CONSTRAINED_KWARGS}")

    processor = AutoProcessor.from_pretrained(args.model, **processor_kwargs)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model,
        **load_kwargs,
    ).to(device)
    model.eval()

    tokenizer = processor.tokenizer
    vocab = tokenizer.get_vocab()
    forced = [[1, vocab["<|zh|>"]], [2, vocab["<|transcribe|>"]]]
    special_ids = set(tokenizer.all_special_ids)
    timestamp_begin = tokenizer.convert_tokens_to_ids("<|0.00|>")

    metadata_path.write_text(
        json.dumps(
            {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "script": Path(__file__).name,
                "purpose": "minimal_phase2_four_way_comparison",
                "variants": VARIANT_ORDER,
                "important_note": (
                    "Evidence Stop is post-hoc truncation after full generation; "
                    "it is not yet compute-saving online early stopping."
                ),
                "source_detail": str(source_path),
                "model": args.model,
                "revision": args.revision,
                "transformers": transformers.__version__,
                "gpu": args.gpu,
                "thresholds": thresholds,
                "calibration": calibration,
                "window_size": args.window_size,
                "consecutive_windows": args.consecutive_windows,
                "minimum_tokens": args.minimum_tokens,
                "max_loop_ngram": args.max_loop_ngram,
                "evidence_loop_max_gap": args.evidence_loop_max_gap,
                "constrained_kwargs": CONSTRAINED_KWARGS,
                "forced_decoder_ids": forced,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    fields = [
        "sample_key",
        "stem",
        "dataset",
        "package_file",
        "gt_text",
        "variant",
        "baseline_exact_match",
        "evidence_detected",
        "evidence_rollback_token",
        "evidence_decision_token",
        "loop_detected",
        "loop_onset_token",
        "loop_decision_token",
        "loop_ngram_size",
        "evidence_loop_gap",
        "evidence_stop_triggered",
        "rollback_token",
        "decision_token",
        "output_text_before",
        "output_text_after",
        "output_changed",
        "output_ratio_before",
        "output_ratio_after",
        "is_hallucination_before",
        "is_hallucination_after",
        "mer_before",
        "mer_after",
        "mer_change",
        "ref_units_after",
        "substitutions_after",
        "deletions_after",
        "insertions_after",
        "content_tokens_before",
        "content_tokens_after",
        "runtime_generate_s",
        "runtime_grounding_s",
        "alignment_heads",
        "error",
    ]

    detail_rows = []
    with detail_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()

        for source_row in tqdm(source_rows, desc=args.tag):
            stem = source_row.get("stem", "")
            gt_text = source_row.get("gt_text", "")
            gt_chars = int(
                core.safe_float(
                    source_row.get("gt_chars"),
                    len(gt_text.replace(" ", "")),
                )
            )
            error = ""
            baseline_analysis = None
            constrained_analysis = None
            baseline_runtime = 0.0
            constrained_runtime = 0.0

            try:
                audio = core.load_mono_16k(
                    core.resolve_path(source_row["package_file"]),
                    np,
                    torchaudio,
                )
                features, feature_attention_mask = core.prepare_inputs(
                    processor,
                    audio,
                    device,
                    dtype,
                )

                def generate(extra_kwargs):
                    start = time.perf_counter()
                    with torch.inference_mode():
                        sequence = model.generate(
                            input_features=features,
                            attention_mask=feature_attention_mask,
                            forced_decoder_ids=forced,
                            num_beams=1,
                            do_sample=False,
                            **extra_kwargs,
                        )
                    if device == "cuda":
                        torch.cuda.synchronize()
                    return sequence, time.perf_counter() - start

                baseline_sequence, baseline_runtime = generate({})
                constrained_sequence, constrained_runtime = generate(
                    CONSTRAINED_KWARGS
                )

                common = {
                    "model": model,
                    "features": features,
                    "feature_attention_mask": feature_attention_mask,
                    "tokenizer": tokenizer,
                    "timestamp_begin": timestamp_begin,
                    "special_ids": special_ids,
                    "thresholds": thresholds,
                    "args": args,
                    "torch": torch,
                    "np": np,
                }
                baseline_analysis = analyze_sequence(
                    sequences=baseline_sequence,
                    **common,
                )
                constrained_analysis = analyze_sequence(
                    sequences=constrained_sequence,
                    **common,
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

            if baseline_analysis is None:
                baseline_raw = source_row.get("output_text", "")
                empty_analysis = {
                    "raw_text": baseline_raw,
                    "stopped_text": baseline_raw,
                    "evidence": None,
                    "loop": None,
                    "gap": None,
                    "triggered": False,
                    "rollback_token": None,
                    "decision_token": None,
                    "content_tokens_raw": 0,
                    "content_tokens_stopped": 0,
                    "grounding_runtime_s": 0.0,
                    "alignment_heads": "",
                }
                baseline_analysis = empty_analysis
                constrained_analysis = dict(empty_analysis)

            baseline_text = baseline_analysis["raw_text"]
            baseline_metrics = core.text_metrics(
                gt_text,
                baseline_text,
                gt_chars,
                jiwer,
                normalize_text,
                _syn_normalize,
            )
            exact_match = (
                baseline_text.strip()
                == source_row.get("output_text", "").strip()
            )

            variants = [
                ("baseline", baseline_analysis, baseline_analysis["raw_text"], baseline_runtime),
                ("constrained", constrained_analysis, constrained_analysis["raw_text"], constrained_runtime),
                ("evidence_stop", baseline_analysis, baseline_analysis["stopped_text"], baseline_runtime),
                (
                    "constrained_evidence_stop",
                    constrained_analysis,
                    constrained_analysis["stopped_text"],
                    constrained_runtime,
                ),
            ]

            for variant, analysis, output_text, runtime_generate in variants:
                after = core.text_metrics(
                    gt_text,
                    output_text,
                    gt_chars,
                    jiwer,
                    normalize_text,
                    _syn_normalize,
                )
                evidence = analysis["evidence"]
                loop = analysis["loop"]
                uses_stop = variant in {
                    "evidence_stop",
                    "constrained_evidence_stop",
                }
                row = {
                    "sample_key": source_row.get("sample_key", ""),
                    "stem": stem,
                    "dataset": source_row.get("dataset", ""),
                    "package_file": source_row.get("package_file", ""),
                    "gt_text": gt_text,
                    "variant": variant,
                    "baseline_exact_match": exact_match,
                    "evidence_detected": evidence is not None,
                    "evidence_rollback_token": (
                        evidence["rollback_token"] if evidence else ""
                    ),
                    "evidence_decision_token": (
                        evidence["decision_token"] if evidence else ""
                    ),
                    "loop_detected": loop is not None,
                    "loop_onset_token": loop["onset_token"] if loop else "",
                    "loop_decision_token": loop["decision_token"] if loop else "",
                    "loop_ngram_size": loop["ngram_size"] if loop else "",
                    "evidence_loop_gap": (
                        analysis["gap"] if analysis["gap"] is not None else ""
                    ),
                    "evidence_stop_triggered": (
                        analysis["triggered"] if uses_stop else False
                    ),
                    "rollback_token": (
                        analysis["rollback_token"]
                        if uses_stop and analysis["rollback_token"] is not None
                        else ""
                    ),
                    "decision_token": (
                        analysis["decision_token"]
                        if uses_stop and analysis["decision_token"] is not None
                        else ""
                    ),
                    "output_text_before": baseline_text,
                    "output_text_after": output_text,
                    "output_changed": output_text != baseline_text,
                    "output_ratio_before": baseline_metrics["output_ratio"],
                    "output_ratio_after": after["output_ratio"],
                    "is_hallucination_before": baseline_metrics["is_hallucination"],
                    "is_hallucination_after": after["is_hallucination"],
                    "mer_before": baseline_metrics["mer"],
                    "mer_after": after["mer"],
                    "mer_change": after["mer"] - baseline_metrics["mer"],
                    "ref_units_after": after["ref_units"],
                    "substitutions_after": after["substitutions"],
                    "deletions_after": after["deletions"],
                    "insertions_after": after["insertions"],
                    "content_tokens_before": analysis["content_tokens_raw"],
                    "content_tokens_after": (
                        analysis["content_tokens_stopped"]
                        if uses_stop else analysis["content_tokens_raw"]
                    ),
                    "runtime_generate_s": runtime_generate,
                    "runtime_grounding_s": analysis["grounding_runtime_s"],
                    "alignment_heads": analysis["alignment_heads"],
                    "error": error,
                }
                writer.writerow(row)
                detail_rows.append(row)
            handle.flush()

    write_summary(detail_rows, summary_path)
    print("\nSummary")
    print(summary_path.read_text(encoding="utf-8"))
    print(f"Detail  : {detail_path}")
    print(f"Summary : {summary_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
