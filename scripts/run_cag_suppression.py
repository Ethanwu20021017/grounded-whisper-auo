"""
CAG-gated constrained re-decoding for Grounded-Whisper.

This script never recomputes or changes CAG. It reads an existing cag_detail.csv,
uses the frozen Top-1 AND Noise-JS gate, and only re-decodes gated samples.
Ungated samples are copied unchanged. Three conservative decoding variants are
evaluated in one model load: no-repeat trigram, repetition penalty, and both.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parents[1]
SR = 16000
RATIO_THRESHOLD = 2.0
TOP1_THRESHOLD = 0.7108843537414966
NOISE_JS_THRESHOLD = 0.05600888452620991

VARIANTS = {
    "baseline": {},
    "no_repeat_3": {"no_repeat_ngram_size": 3},
    "rep_penalty_115": {"repetition_penalty": 1.15},
    "combined": {
        "no_repeat_ngram_size": 3,
        "repetition_penalty": 1.15,
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="CAG-gated constrained decoding suppression"
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--model", default="openai/whisper-small")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--detail_csv", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument(
        "--output_dir",
        default=str(PACKAGE_DIR / "suppression_results"),
    )
    parser.add_argument(
        "--label",
        choices=["all", "hallucination", "normal"],
        default="all",
    )
    parser.add_argument(
        "--selection",
        choices=["random", "highest_ratio", "highest_risk"],
        default="random",
    )
    parser.add_argument("--sample_size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260908)
    parser.add_argument("--top1_threshold", type=float, default=TOP1_THRESHOLD)
    parser.add_argument("--noise_js_threshold", type=float, default=NOISE_JS_THRESHOLD)
    return parser.parse_args()


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def safe_float(value, default=None):
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def to_bool(value):
    return str(value).strip().lower() == "true"


def choose_rows(rows, args):
    usable = [row for row in rows if not row.get("error", "").strip()]
    if args.label == "hallucination":
        usable = [row for row in usable if to_bool(row.get("current_is_hallucination"))]
    elif args.label == "normal":
        usable = [row for row in usable if not to_bool(row.get("current_is_hallucination"))]

    if args.selection == "highest_ratio":
        usable.sort(key=lambda row: safe_float(row.get("output_ratio"), -math.inf), reverse=True)
    elif args.selection == "highest_risk":
        usable.sort(
            key=lambda row: (
                safe_float(row.get("top1_agreement_mean"), -math.inf),
                -safe_float(row.get("noise_js_mean"), math.inf),
            ),
            reverse=True,
        )
    else:
        random.Random(args.seed).shuffle(usable)

    if args.sample_size is not None:
        if args.sample_size <= 0:
            raise ValueError("--sample_size must be positive")
        usable = usable[: args.sample_size]
    return usable


def is_gated(row, args):
    top1 = safe_float(row.get("top1_agreement_mean"))
    noise_js = safe_float(row.get("noise_js_mean"))
    return (
        top1 is not None
        and noise_js is not None
        and top1 >= args.top1_threshold
        and noise_js <= args.noise_js_threshold
    )


def load_mono_16k(path, np, torchaudio):
    wav, sample_rate = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sample_rate != SR:
        wav = torchaudio.functional.resample(wav, sample_rate, SR)
    return wav.squeeze(0).numpy().astype(np.float32, copy=False)


def prepare_inputs(processor, audio, device, dtype):
    inputs = processor(
        audio,
        sampling_rate=SR,
        return_tensors="pt",
        return_attention_mask=True,
    )
    features = inputs.input_features.to(device=device, dtype=dtype)
    attention_mask = inputs.attention_mask.to(device=device)
    return features, attention_mask


def normalize_pair(ref, hyp, normalize_text, syn_normalize):
    return (
        syn_normalize(normalize_text(ref or "")),
        syn_normalize(normalize_text(hyp or "")),
    )


def error_measures(ref, hyp, jiwer, normalize_text, syn_normalize):
    ref_norm, hyp_norm = normalize_pair(ref, hyp, normalize_text, syn_normalize)
    if hasattr(jiwer, "compute_measures"):
        result = jiwer.compute_measures(ref_norm, hyp_norm)
        substitutions = result["substitutions"]
        deletions = result["deletions"]
        insertions = result["insertions"]
    else:
        result = jiwer.process_words(ref_norm, hyp_norm)
        substitutions = result.substitutions
        deletions = result.deletions
        insertions = result.insertions
    ref_units = len(ref_norm.split())
    errors = substitutions + deletions + insertions
    return {
        "mer": errors / ref_units if ref_units else 0.0,
        "ref_units": ref_units,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
    }


def text_metrics(gt_text, output_text, gt_chars, jiwer, normalize_text, syn_normalize):
    output_chars = len((output_text or "").replace(" ", ""))
    ratio = output_chars / max(gt_chars, 1)
    errors = error_measures(gt_text, output_text, jiwer, normalize_text, syn_normalize)
    return {
        "output_chars": output_chars,
        "output_ratio": ratio,
        "is_hallucination": ratio > RATIO_THRESHOLD,
        **errors,
    }


def generate_text(model, processor, features, attention_mask, forced, kwargs, torch):
    generate_kwargs = {
        "input_features": features,
        "attention_mask": attention_mask,
        "forced_decoder_ids": forced,
        "num_beams": 1,
        "do_sample": False,
        **kwargs,
    }
    with torch.inference_mode():
        sequences = model.generate(**generate_kwargs)
    return processor.tokenizer.decode(
        sequences[0].tolist(), skip_special_tokens=True
    ).strip()


def summarize(detail_rows, summary_path):
    fields = [
        "variant", "selected", "gated", "changed_outputs",
        "hallucinations_before", "hallucinations_after", "hallucination_reduction",
        "mean_mer_before", "mean_mer_after", "mean_mer_change",
        "substitution_rate_after", "deletion_rate_after", "insertion_rate_after",
        "mean_output_ratio_before", "mean_output_ratio_after", "errors",
    ]
    output = []
    for variant in VARIANTS:
        rows = [row for row in detail_rows if row["variant"] == variant]
        successful = [row for row in rows if not row["error"]]
        total_units = sum(int(row["ref_units_after"]) for row in successful)
        before_hall = sum(to_bool(row["is_hallucination_before"]) for row in successful)
        after_hall = sum(to_bool(row["is_hallucination_after"]) for row in successful)
        mean_before_mer = statistics.fmean(float(row["mer_before"]) for row in successful) if successful else ""
        mean_after_mer = statistics.fmean(float(row["mer_after"]) for row in successful) if successful else ""
        mean_before_ratio = statistics.fmean(float(row["output_ratio_before"]) for row in successful) if successful else ""
        mean_after_ratio = statistics.fmean(float(row["output_ratio_after"]) for row in successful) if successful else ""
        output.append({
            "variant": variant,
            "selected": len(rows),
            "gated": sum(to_bool(row["cag_gate"]) for row in rows),
            "changed_outputs": sum(to_bool(row["output_changed"]) for row in successful),
            "hallucinations_before": before_hall,
            "hallucinations_after": after_hall,
            "hallucination_reduction": before_hall - after_hall,
            "mean_mer_before": mean_before_mer,
            "mean_mer_after": mean_after_mer,
            "mean_mer_change": mean_after_mer - mean_before_mer if successful else "",
            "substitution_rate_after": sum(int(row["substitutions_after"]) for row in successful) / total_units if total_units else "",
            "deletion_rate_after": sum(int(row["deletions_after"]) for row in successful) / total_units if total_units else "",
            "insertion_rate_after": sum(int(row["insertions_after"]) for row in successful) / total_units if total_units else "",
            "mean_output_ratio_before": mean_before_ratio,
            "mean_output_ratio_after": mean_after_ratio,
            "errors": len(rows) - len(successful),
        })
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import jiwer
    import numpy as np
    import torch
    import torchaudio
    from tqdm import tqdm
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    scripts_dir = PACKAGE_DIR / "scripts"
    sys.path.insert(0, str(scripts_dir))
    from calculate_mer import normalize_text, _syn_normalize

    source_rows = choose_rows(read_csv(args.detail_csv), args)
    if not source_rows:
        raise RuntimeError("No rows selected")

    output_dir = Path(args.output_dir) / args.tag
    output_dir.mkdir(parents=True, exist_ok=False)
    detail_path = output_dir / "suppression_detail.csv"
    summary_path = output_dir / "suppression_summary.csv"
    metadata_path = output_dir / "metadata.json"

    gated_count = sum(is_gated(row, args) for row in source_rows)
    print(f"Selected: {len(source_rows)}  gated: {gated_count}")
    print(f"Output  : {output_dir}")

    processor = model = device = dtype = forced = None
    if gated_count:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        load_kwargs = {"torch_dtype": dtype}
        processor_kwargs = {}
        if args.revision:
            load_kwargs["revision"] = args.revision
            processor_kwargs["revision"] = args.revision
        processor = AutoProcessor.from_pretrained(args.model, **processor_kwargs)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, **load_kwargs).to(device)
        model.eval()
        vocab = processor.tokenizer.get_vocab()
        forced = [[1, vocab["<|zh|>"]], [2, vocab["<|transcribe|>"]]]

    metadata_path.write_text(json.dumps({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_detail": str(Path(args.detail_csv).resolve()),
        "model": args.model,
        "revision": args.revision,
        "gpu": args.gpu,
        "label": args.label,
        "selection": args.selection,
        "sample_size": args.sample_size,
        "seed": args.seed,
        "top1_threshold": args.top1_threshold,
        "noise_js_threshold": args.noise_js_threshold,
        "variants": VARIANTS,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    fieldnames = [
        "sample_key", "stem", "dataset", "package_file", "gt_text",
        "variant", "cag_gate", "top1_agreement_mean", "noise_js_mean",
        "output_text_before", "output_text_after", "output_changed",
        "output_ratio_before", "output_ratio_after",
        "is_hallucination_before", "is_hallucination_after",
        "mer_before", "mer_after", "mer_change",
        "ref_units_after", "substitutions_after", "deletions_after", "insertions_after",
        "runtime_generate_s", "error",
    ]
    detail_rows = []
    with detail_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in tqdm(source_rows, desc=args.tag):
            gate = is_gated(row, args)
            gt_text = row.get("gt_text", "")
            gt_chars = int(safe_float(row.get("gt_chars"), len(gt_text.replace(" ", ""))))
            baseline_text = row.get("output_text", "")
            baseline_metrics = text_metrics(
                gt_text, baseline_text, gt_chars, jiwer, normalize_text, _syn_normalize
            )

            generated = {}
            generation_errors = {}
            generation_times = {}
            if gate:
                try:
                    audio_path = PACKAGE_DIR / row["package_file"]
                    audio = load_mono_16k(audio_path, np, torchaudio)
                    features, attention_mask = prepare_inputs(processor, audio, device, dtype)
                    for variant, kwargs in VARIANTS.items():
                        if variant == "baseline":
                            generated[variant] = baseline_text
                            generation_times[variant] = 0.0
                            continue
                        start = time.perf_counter()
                        generated[variant] = generate_text(
                            model, processor, features, attention_mask,
                            forced, kwargs, torch,
                        )
                        if device == "cuda":
                            torch.cuda.synchronize()
                        generation_times[variant] = time.perf_counter() - start
                except Exception as exc:
                    for variant in VARIANTS:
                        generated.setdefault(variant, baseline_text)
                        generation_times.setdefault(variant, 0.0)
                        if variant != "baseline":
                            generation_errors[variant] = f"{type(exc).__name__}: {exc}"
            else:
                for variant in VARIANTS:
                    generated[variant] = baseline_text
                    generation_times[variant] = 0.0

            for variant, output_text in generated.items():
                after = text_metrics(
                    gt_text, output_text, gt_chars, jiwer, normalize_text, _syn_normalize
                )
                detail = {
                    "sample_key": row.get("sample_key", ""),
                    "stem": row.get("stem", ""),
                    "dataset": row.get("dataset", ""),
                    "package_file": row.get("package_file", ""),
                    "gt_text": gt_text,
                    "variant": variant,
                    "cag_gate": gate,
                    "top1_agreement_mean": row.get("top1_agreement_mean", ""),
                    "noise_js_mean": row.get("noise_js_mean", ""),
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
                    "runtime_generate_s": generation_times.get(variant, 0.0),
                    "error": generation_errors.get(variant, ""),
                }
                writer.writerow(detail)
                detail_rows.append(detail)
            handle.flush()

    summarize(detail_rows, summary_path)
    print("\nSummary")
    print(summary_path.read_text(encoding="utf-8"))
    print(f"Detail : {detail_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
