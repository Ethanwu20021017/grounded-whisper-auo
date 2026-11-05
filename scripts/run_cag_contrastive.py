"""
CAG-gated counterfactual contrastive decoding for Grounded-Whisper.

This script is intentionally separate from run_cag_lite.py and the first
constrained suppression script.  It reads frozen CAG measurements, activates
only on the frozen Top-1 AND Noise-JS gate, and compares:

  baseline       existing Whisper output (no re-decoding)
  constrained    no-repeat trigram + repetition penalty 1.15
  cf_silence     constrained + original-vs-silence contrast
  cf_shift       constrained + original-vs-time-shift contrast
  cf_noise       constrained + original-vs-noise contrast
  cf_all         constrained + equal-weighted three-branch contrast

At each decoding step, counterfactual variants reward tokens whose probability
is higher with the original audio than with the altered audio:

  score = log p(token | original) + alpha * clamp(
              log p(token | original) - mean log p(token | counterfactuals))

Only the original model's top-k finite candidates are eligible.  This keeps the
contrastive bonus from promoting implausible tokens.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PACKAGE_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_cag_suppression import (  # noqa: E402
    NOISE_JS_THRESHOLD,
    TOP1_THRESHOLD,
    choose_rows,
    is_gated,
    load_mono_16k,
    prepare_inputs,
    read_csv,
    safe_float,
    text_metrics,
    to_bool,
)


SR = 16000
VARIANTS = (
    "baseline",
    "constrained",
    "cf_silence",
    "cf_shift",
    "cf_noise",
    "cf_all",
)
BRANCHES_BY_VARIANT = {
    "cf_silence": ("silence",),
    "cf_shift": ("shift",),
    "cf_noise": ("noise",),
    "cf_all": ("silence", "shift", "noise"),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="CAG-gated three-branch counterfactual contrastive decoding"
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--model", default="openai/whisper-small")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--detail_csv", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument(
        "--output_dir", default=str(PACKAGE_DIR / "suppression_results")
    )
    parser.add_argument(
        "--label", choices=["all", "hallucination", "normal"], default="all"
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
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--candidate_topk", type=int, default=10)
    parser.add_argument("--contrast_cap", type=float, default=5.0)
    parser.add_argument("--shift_seconds", type=float, default=1.0)
    parser.add_argument("--noise_snr_db", type=float, default=0.0)
    parser.add_argument("--max_new_tokens", type=int, default=440)
    return parser.parse_args()


def deterministic_seed(sample_key, base_seed):
    digest = hashlib.sha256(
        f"{base_seed}:{sample_key}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "little") % (2**32)


def make_counterfactuals(audio, sample_key, args, np):
    silence = np.zeros_like(audio)

    shift_samples = max(0, int(round(args.shift_seconds * SR)))
    shift = np.zeros_like(audio)
    if shift_samples == 0:
        shift[:] = audio
    elif shift_samples < len(audio):
        shift[shift_samples:] = audio[:-shift_samples]

    rng = np.random.default_rng(deterministic_seed(sample_key, args.seed))
    raw_noise = rng.standard_normal(audio.shape).astype(np.float32)
    signal_power = float(np.mean(np.square(audio, dtype=np.float64)))
    noise_power = float(np.mean(np.square(raw_noise, dtype=np.float64)))
    if signal_power <= 1e-12 or noise_power <= 1e-12:
        noise = raw_noise * 1e-4
    else:
        target_noise_power = signal_power / (10.0 ** (args.noise_snr_db / 10.0))
        noise = raw_noise * math.sqrt(target_noise_power / noise_power)
    noisy = (audio + noise).astype(np.float32, copy=False)

    return {"silence": silence, "shift": shift, "noise": noisy}


class CounterfactualContrastProcessor:
    def __init__(
        self,
        model,
        encoder_outputs,
        alpha,
        candidate_topk,
        contrast_cap,
        torch,
    ):
        self.model = model
        self.encoder_outputs = encoder_outputs
        self.alpha = alpha
        self.candidate_topk = candidate_topk
        self.contrast_cap = contrast_cap
        self.torch = torch

    def __call__(self, input_ids, scores):
        torch = self.torch
        finite_counts = torch.isfinite(scores).sum(dim=-1)
        if int(finite_counts.min().item()) <= 1:
            return scores

        with torch.inference_mode():
            cf_logprobs = []
            for encoder_output in self.encoder_outputs:
                logits = self.model(
                    encoder_outputs=encoder_output,
                    decoder_input_ids=input_ids,
                    use_cache=False,
                    return_dict=True,
                ).logits[:, -1, :].float()
                cf_logprobs.append(torch.log_softmax(logits, dim=-1))

        original_logprobs = torch.log_softmax(scores.float(), dim=-1)
        mean_cf_logprobs = torch.stack(cf_logprobs, dim=0).mean(dim=0)
        contrast = (original_logprobs - mean_cf_logprobs).clamp(
            min=-self.contrast_cap,
            max=self.contrast_cap,
        )
        adjusted = original_logprobs + self.alpha * contrast

        vocab_size = scores.shape[-1]
        k = min(self.candidate_topk, vocab_size)
        _, candidate_ids = torch.topk(scores, k=k, dim=-1)
        candidate_values = adjusted.gather(-1, candidate_ids)
        output = torch.full_like(adjusted, -torch.inf)
        output.scatter_(-1, candidate_ids, candidate_values)
        return output.to(dtype=scores.dtype)


def encode_counterfactuals(model, processor, counterfactuals, device, dtype, torch):
    outputs = {}
    with torch.inference_mode():
        for name, audio in counterfactuals.items():
            features, _ = prepare_inputs(processor, audio, device, dtype)
            outputs[name] = model.get_encoder()(
                features,
                return_dict=True,
            )
    return outputs


def generate_variant(
    variant,
    model,
    processor,
    original_features,
    original_attention_mask,
    cf_encoder_outputs,
    forced,
    args,
    torch,
):
    kwargs = {
        "input_features": original_features,
        "attention_mask": original_attention_mask,
        "forced_decoder_ids": forced,
        "num_beams": 1,
        "do_sample": False,
        "no_repeat_ngram_size": 3,
        "repetition_penalty": 1.15,
        "max_new_tokens": args.max_new_tokens,
    }

    branches = BRANCHES_BY_VARIANT.get(variant)
    if branches:
        contrast_processor = CounterfactualContrastProcessor(
            model=model,
            encoder_outputs=[cf_encoder_outputs[name] for name in branches],
            alpha=args.alpha,
            candidate_topk=args.candidate_topk,
            contrast_cap=args.contrast_cap,
            torch=torch,
        )
        kwargs["logits_processor"] = [contrast_processor]

    with torch.inference_mode():
        sequence = model.generate(**kwargs)
    return processor.tokenizer.decode(
        sequence[0].tolist(), skip_special_tokens=True
    ).strip()


def summarize(detail_rows, summary_path):
    fields = [
        "variant",
        "selected",
        "gated",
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
        "mean_runtime_generate_s",
        "errors",
    ]
    output = []
    for variant in VARIANTS:
        rows = [row for row in detail_rows if row["variant"] == variant]
        successful = [row for row in rows if not row["error"]]
        total_units = sum(int(row["ref_units_after"]) for row in successful)
        before_hall = sum(to_bool(row["is_hallucination_before"]) for row in successful)
        after_hall = sum(to_bool(row["is_hallucination_after"]) for row in successful)
        before_mer = (
            statistics.fmean(float(row["mer_before"]) for row in successful)
            if successful
            else ""
        )
        after_mer = (
            statistics.fmean(float(row["mer_after"]) for row in successful)
            if successful
            else ""
        )
        before_ratio = (
            statistics.fmean(float(row["output_ratio_before"]) for row in successful)
            if successful
            else ""
        )
        after_ratio = (
            statistics.fmean(float(row["output_ratio_after"]) for row in successful)
            if successful
            else ""
        )
        runtime_rows = [row for row in successful if to_bool(row["cag_gate"])]
        output.append({
            "variant": variant,
            "selected": len(rows),
            "gated": sum(to_bool(row["cag_gate"]) for row in rows),
            "changed_outputs": sum(to_bool(row["output_changed"]) for row in successful),
            "hallucinations_before": before_hall,
            "hallucinations_after": after_hall,
            "hallucination_reduction": before_hall - after_hall,
            "mean_mer_before": before_mer,
            "mean_mer_after": after_mer,
            "mean_mer_change": after_mer - before_mer if successful else "",
            "substitution_rate_after": (
                sum(int(row["substitutions_after"]) for row in successful) / total_units
                if total_units else ""
            ),
            "deletion_rate_after": (
                sum(int(row["deletions_after"]) for row in successful) / total_units
                if total_units else ""
            ),
            "insertion_rate_after": (
                sum(int(row["insertions_after"]) for row in successful) / total_units
                if total_units else ""
            ),
            "mean_output_ratio_before": before_ratio,
            "mean_output_ratio_after": after_ratio,
            "mean_runtime_generate_s": (
                statistics.fmean(float(row["runtime_generate_s"]) for row in runtime_rows)
                if runtime_rows else 0.0
            ),
            "errors": len(rows) - len(successful),
        })

    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)


def main():
    args = parse_args()
    if args.alpha < 0:
        raise ValueError("--alpha must be non-negative")
    if args.candidate_topk <= 0:
        raise ValueError("--candidate_topk must be positive")
    if args.max_new_tokens <= 0:
        raise ValueError("--max_new_tokens must be positive")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import jiwer
    import numpy as np
    import torch
    import torchaudio
    from tqdm import tqdm
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    from calculate_mer import normalize_text, _syn_normalize

    source_rows = choose_rows(read_csv(args.detail_csv), args)
    if not source_rows:
        raise RuntimeError("No rows selected")

    output_dir = Path(args.output_dir) / args.tag
    output_dir.mkdir(parents=True, exist_ok=False)
    detail_path = output_dir / "contrastive_detail.csv"
    summary_path = output_dir / "contrastive_summary.csv"
    metadata_path = output_dir / "metadata.json"

    gated_count = sum(is_gated(row, args) for row in source_rows)
    print(f"Selected: {len(source_rows)}  gated: {gated_count}")
    print(f"Output  : {output_dir}")

    processor = model = device = dtype = forced = None
    if gated_count:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        model_kwargs = {"torch_dtype": dtype}
        processor_kwargs = {}
        if args.revision:
            model_kwargs["revision"] = args.revision
            processor_kwargs["revision"] = args.revision
        processor = AutoProcessor.from_pretrained(args.model, **processor_kwargs)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            args.model, **model_kwargs
        ).to(device)
        model.eval()
        vocab = processor.tokenizer.get_vocab()
        forced = [[1, vocab["<|zh|>"]], [2, vocab["<|transcribe|>"]]]

    metadata_path.write_text(
        json.dumps({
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
            "alpha": args.alpha,
            "candidate_topk": args.candidate_topk,
            "contrast_cap": args.contrast_cap,
            "shift_seconds": args.shift_seconds,
            "noise_snr_db": args.noise_snr_db,
            "max_new_tokens": args.max_new_tokens,
            "variants": VARIANTS,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    fieldnames = [
        "sample_key", "stem", "dataset", "package_file", "gt_text",
        "variant", "branches", "cag_gate", "top1_agreement_mean", "noise_js_mean",
        "output_text_before", "output_text_after", "output_changed",
        "output_ratio_before", "output_ratio_after",
        "is_hallucination_before", "is_hallucination_after",
        "mer_before", "mer_after", "mer_change", "ref_units_after",
        "substitutions_after", "deletions_after", "insertions_after",
        "runtime_generate_s", "error",
    ]
    detail_rows = []
    with detail_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for row in tqdm(source_rows, desc=args.tag):
            gate = is_gated(row, args)
            gt_text = row.get("gt_text", "")
            gt_chars = int(safe_float(
                row.get("gt_chars"), len(gt_text.replace(" ", ""))
            ))
            baseline_text = row.get("output_text", "")
            baseline_metrics = text_metrics(
                gt_text, baseline_text, gt_chars,
                jiwer, normalize_text, _syn_normalize,
            )

            generated = {variant: baseline_text for variant in VARIANTS}
            generation_times = {variant: 0.0 for variant in VARIANTS}
            generation_errors = {}

            if gate:
                try:
                    sample_key = row.get("sample_key") or row.get("stem") or row.get("package_file")
                    audio_path = PACKAGE_DIR / row["package_file"]
                    audio = load_mono_16k(audio_path, np, torchaudio)
                    original_features, original_attention_mask = prepare_inputs(
                        processor, audio, device, dtype
                    )
                    counterfactuals = make_counterfactuals(
                        audio, sample_key, args, np
                    )
                    cf_encoder_outputs = encode_counterfactuals(
                        model, processor, counterfactuals, device, dtype, torch
                    )

                    for variant in VARIANTS:
                        if variant == "baseline":
                            continue
                        start = time.perf_counter()
                        try:
                            generated[variant] = generate_variant(
                                variant, model, processor,
                                original_features, original_attention_mask,
                                cf_encoder_outputs, forced, args, torch,
                            )
                            if device == "cuda":
                                torch.cuda.synchronize()
                            generation_times[variant] = time.perf_counter() - start
                        except Exception as exc:
                            generation_errors[variant] = f"{type(exc).__name__}: {exc}"
                except Exception as exc:
                    for variant in VARIANTS:
                        if variant != "baseline":
                            generation_errors[variant] = f"{type(exc).__name__}: {exc}"

            for variant in VARIANTS:
                output_text = generated[variant]
                after = text_metrics(
                    gt_text, output_text, gt_chars,
                    jiwer, normalize_text, _syn_normalize,
                )
                detail = {
                    "sample_key": row.get("sample_key", ""),
                    "stem": row.get("stem", ""),
                    "dataset": row.get("dataset", ""),
                    "package_file": row.get("package_file", ""),
                    "gt_text": gt_text,
                    "variant": variant,
                    "branches": "+".join(BRANCHES_BY_VARIANT.get(variant, ())),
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
                    "runtime_generate_s": generation_times[variant],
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
