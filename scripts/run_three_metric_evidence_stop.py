"""Three-metric evidence-gated loop truncation for Grounded-Whisper.

Version 1 deliberately preserves Hugging Face ``generate()`` as the baseline
decoder.  It then performs one teacher-forced forward pass to obtain token-level
cross-attention, detects weak acoustic grounding, confirms an exact token loop,
and truncates the generated suffix at the loop onset.

This is output-level evidence-based truncation, not yet compute-saving online
early stopping.  Keeping that distinction explicit lets us validate MER,
insertion, deletion, and normal-output changes before replacing Whisper's
generation loop.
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
DEFAULT_MODEL = "openai/whisper-small"
DEFAULT_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Grounded-Whisper evidence-gated exact-loop truncation "
            "(post-hoc validation version)"
        )
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--detail_csv", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument(
        "--output_dir",
        default=str(PACKAGE_DIR / "three_metric_stop_results"),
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
            / "three_metric_results"
            / "paired12_v2"
            / "test1_clean"
        ),
    )
    parser.add_argument("--duration_threshold", type=float, default=None)
    parser.add_argument("--token_confidence_threshold", type=float, default=None)
    parser.add_argument("--alignment_threshold", type=float, default=None)
    parser.add_argument("--window_size", type=int, default=8)
    parser.add_argument("--consecutive_windows", type=int, default=4)
    parser.add_argument("--minimum_tokens", type=int, default=12)
    parser.add_argument("--max_loop_ngram", type=int, default=24)
    parser.add_argument("--evidence_loop_max_gap", type=int, default=64)
    return parser.parse_args()


def resolve_path(path_text):
    path = Path(path_text)
    return path if path.is_absolute() else PACKAGE_DIR / path


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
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

    if args.stem is not None:
        usable = [row for row in usable if row.get("stem") == args.stem]
        if len(usable) != 1:
            raise RuntimeError(
                f"stem={args.stem!r} 應恰好對應一筆資料，實際為 {len(usable)} 筆"
            )
        return usable

    if args.label == "hallucination":
        usable = [
            row for row in usable
            if to_bool(row.get("current_is_hallucination"))
        ]
    elif args.label == "normal":
        usable = [
            row for row in usable
            if not to_bool(row.get("current_is_hallucination"))
        ]

    if args.selection == "highest_ratio":
        usable.sort(
            key=lambda row: safe_float(row.get("output_ratio"), -math.inf),
            reverse=True,
        )
    else:
        random.Random(args.seed).shuffle(usable)

    if args.sample_size is not None:
        if args.sample_size <= 0:
            raise ValueError("--sample_size must be positive")
        usable = usable[: args.sample_size]
    return usable


def load_mono_16k(path, np, torchaudio):
    waveform, sample_rate = torchaudio.load(str(path))
    if waveform.ndim == 2:
        waveform = waveform.mean(dim=0)
    else:
        waveform = waveform.reshape(-1)
    if sample_rate != SR:
        waveform = torchaudio.functional.resample(waveform, sample_rate, SR)
    return waveform.detach().cpu().float().numpy().astype(np.float32, copy=False)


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
    errors = error_measures(
        gt_text,
        output_text,
        jiwer,
        normalize_text,
        syn_normalize,
    )
    return {
        "output_chars": output_chars,
        "output_ratio": ratio,
        "is_hallucination": ratio > RATIO_THRESHOLD,
        **errors,
    }


def select_alignment_attention(cross_attentions, generation_config, torch):
    configured_heads = getattr(generation_config, "alignment_heads", None)
    selected = []
    selected_names = []

    if configured_heads:
        for layer_index, head_index in configured_heads:
            if layer_index < len(cross_attentions):
                layer = cross_attentions[layer_index]
                if head_index < layer.shape[1]:
                    selected.append(layer[0, head_index].float())
                    selected_names.append(f"L{layer_index:02d}H{head_index:02d}")

    if not selected:
        first_layer = max(0, len(cross_attentions) // 2)
        for layer_index in range(first_layer, len(cross_attentions)):
            layer = cross_attentions[layer_index]
            for head_index in range(layer.shape[1]):
                selected.append(layer[0, head_index].float())
                selected_names.append(f"L{layer_index:02d}H{head_index:02d}")

    return torch.stack(selected, dim=0).mean(dim=0), selected_names


def make_windows(token_rows, window_size):
    windows = []
    for start in range(0, len(token_rows) - window_size + 1):
        selected = token_rows[start : start + window_size]
        expected = [row["expected_time_s"] for row in selected]
        token_confidence = [
            row["token_distribution_confidence"] for row in selected
        ]
        alignment_confidence = [
            row["alignment_confidence"] for row in selected
        ]
        windows.append(
            {
                "start": selected[0]["content_index"],
                "end": selected[-1]["content_index"],
                "duration_span_s": max(expected) - min(expected),
                "mean_token_confidence": statistics.fmean(token_confidence),
                "mean_alignment_confidence": statistics.fmean(
                    alignment_confidence
                ),
            }
        )
    return windows


def calibrate_thresholds(calibration_dir, window_size, np):
    all_windows = []
    paths = sorted(Path(calibration_dir).glob("*/token_metrics.csv"))
    if not paths:
        raise RuntimeError(f"找不到 clean calibration token CSV：{calibration_dir}")

    for path in paths:
        rows = []
        for index, row in enumerate(read_csv(path)):
            expected = safe_float(row.get("expected_time_s"))
            token_confidence = safe_float(
                row.get("token_distribution_confidence")
            )
            alignment_confidence = safe_float(
                row.get("alignment_confidence")
            )
            if (
                expected is None
                or token_confidence is None
                or alignment_confidence is None
            ):
                continue
            rows.append(
                {
                    "content_index": int(row.get("content_index", index)),
                    "expected_time_s": expected,
                    "token_distribution_confidence": token_confidence,
                    "alignment_confidence": alignment_confidence,
                }
            )
        all_windows.extend(make_windows(rows, window_size))

    if not all_windows:
        raise RuntimeError("Clean calibration 沒有可用窗口")

    return {
        "duration_threshold": float(
            np.percentile(
                [row["duration_span_s"] for row in all_windows], 5
            )
        ),
        "token_confidence_threshold": float(
            np.percentile(
                [row["mean_token_confidence"] for row in all_windows], 95
            )
        ),
        "alignment_threshold": float(
            np.percentile(
                [row["mean_alignment_confidence"] for row in all_windows], 5
            )
        ),
        "clean_windows": len(all_windows),
        "clean_files": len(paths),
    }


def detect_evidence_risk(
    token_rows,
    thresholds,
    window_size,
    consecutive_windows,
    minimum_tokens,
):
    windows = make_windows(token_rows, window_size)
    consecutive = 0

    for index, window in enumerate(windows):
        signals = {
            "low_duration": (
                window["duration_span_s"] <= thresholds["duration_threshold"]
            ),
            "high_token_confidence": (
                window["mean_token_confidence"]
                >= thresholds["token_confidence_threshold"]
            ),
            "low_alignment": (
                window["mean_alignment_confidence"]
                <= thresholds["alignment_threshold"]
            ),
        }
        abnormal = (
            window["end"] + 1 >= minimum_tokens
            and sum(signals.values()) >= 2
        )
        consecutive = consecutive + 1 if abnormal else 0

        if consecutive >= consecutive_windows:
            first_index = index - consecutive_windows + 1
            first_window = windows[first_index]
            return {
                "rollback_token": first_window["start"],
                "decision_token": window["end"],
                "signals": signals,
                "trigger_window": window,
            }
    return None


def detect_exact_loop(content_token_ids, max_ngram):
    for end in range(1, len(content_token_ids) + 1):
        if (
            end >= 3
            and content_token_ids[end - 1]
            == content_token_ids[end - 2]
            == content_token_ids[end - 3]
        ):
            return {
                "onset_token": end - 3,
                "decision_token": end - 1,
                "ngram_size": 1,
            }

        largest_ngram = min(max_ngram, end // 2)
        for ngram_size in range(2, largest_ngram + 1):
            first = content_token_ids[
                end - 2 * ngram_size : end - ngram_size
            ]
            second = content_token_ids[end - ngram_size : end]
            if first == second:
                return {
                    "onset_token": end - 2 * ngram_size,
                    "decision_token": end - 1,
                    "ngram_size": ngram_size,
                }
    return None


def extract_grounding(
    model,
    sequences,
    input_features,
    attention_mask,
    tokenizer,
    timestamp_begin,
    special_ids,
    torch,
    np,
):
    decoder_input_ids = sequences[:, :-1]
    targets = sequences[:, 1:]

    with torch.inference_mode():
        outputs = model(
            input_features=input_features,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
            output_attentions=True,
            return_dict=True,
            use_cache=False,
        )
    if outputs.cross_attentions is None:
        raise RuntimeError("模型沒有回傳 cross_attentions")

    log_probs = torch.log_softmax(outputs.logits.float(), dim=-1)
    token_probs_all = log_probs.exp()
    vocab_size = int(outputs.logits.shape[-1])
    vocab_log_size = max(math.log(max(vocab_size, 2)), 1e-12)
    distribution_entropy_all = -(
        token_probs_all * log_probs
    ).sum(dim=-1)
    distribution_confidence_all = 1.0 - (
        distribution_entropy_all / vocab_log_size
    )

    attention_all, selected_heads = select_alignment_attention(
        outputs.cross_attentions,
        model.generation_config,
        torch,
    )

    positions = []
    for index, token_id in enumerate(targets[0].tolist()):
        is_timestamp = (
            timestamp_begin is not None
            and timestamp_begin >= 0
            and token_id >= timestamp_begin
        )
        if token_id not in special_ids and not is_timestamp:
            positions.append(index)
    if not positions:
        raise RuntimeError("沒有內容 token")

    feature_frames = int(attention_mask.sum().item())
    encoder_frames = min(attention_all.shape[-1], (feature_frames + 1) // 2)
    attention = attention_all[positions, :encoder_frames]
    attention = attention.clamp_min(0)
    attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    attention_np = attention.detach().cpu().numpy().astype(np.float32)

    max_time = encoder_frames * 0.02
    token_rows = []
    content_token_ids = []

    for content_index, position in enumerate(positions):
        token_id = int(targets[0, position].item())
        weights = attention_np[content_index]
        expected_frame = float((weights * np.arange(encoder_frames)).sum())
        peak_frame = int(weights.argmax())
        alignment_radius_frames = 2
        alignment_left = max(0, peak_frame - alignment_radius_frames)
        alignment_right = min(
            encoder_frames,
            peak_frame + alignment_radius_frames + 1,
        )
        alignment_confidence = float(
            weights[alignment_left:alignment_right].sum()
        )
        distribution_confidence = float(
            distribution_confidence_all[0, position].item()
        )
        token_rows.append(
            {
                "content_index": content_index,
                "sequence_target_position": position,
                "token_id": token_id,
                "expected_time_s": min(expected_frame * 0.02, max_time),
                "token_distribution_confidence": distribution_confidence,
                "alignment_confidence": alignment_confidence,
            }
        )
        content_token_ids.append(token_id)

    return {
        "token_rows": token_rows,
        "content_token_ids": content_token_ids,
        "content_positions": positions,
        "selected_heads": selected_heads,
        "encoder_frames": encoder_frames,
    }


def truncate_at_content_onset(sequences, content_positions, onset_token):
    if onset_token < 0 or onset_token >= len(content_positions):
        raise IndexError(
            f"onset_token={onset_token} 超出內容 token 數 {len(content_positions)}"
        )
    target_position = content_positions[onset_token]
    sequence_cut_position = target_position + 1
    return sequences[:, :sequence_cut_position]


def summarize(detail_rows, output_path):
    variants = ["baseline", "three_metric_stop"]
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
        "relative_mer_reduction",
        "substitution_rate_after",
        "deletion_rate_after",
        "insertion_rate_after",
        "mean_output_ratio_before",
        "mean_output_ratio_after",
        "baseline_exact_matches",
        "evidence_detected",
        "loop_detected",
        "combined_triggered",
        "normal_selected",
        "normal_changed_outputs",
        "normal_change_rate",
        "errors",
    ]
    output_rows = []

    for variant in variants:
        rows = [row for row in detail_rows if row["variant"] == variant]
        successful = [row for row in rows if not row["error"]]
        normal_rows = [
            row for row in successful
            if not to_bool(row["is_hallucination_before"])
        ]
        total_units = sum(int(row["ref_units_after"]) for row in successful)
        before_hall = sum(to_bool(row["is_hallucination_before"]) for row in successful)
        after_hall = sum(to_bool(row["is_hallucination_after"]) for row in successful)
        mean_before_mer = (
            statistics.fmean(float(row["mer_before"]) for row in successful)
            if successful else ""
        )
        mean_after_mer = (
            statistics.fmean(float(row["mer_after"]) for row in successful)
            if successful else ""
        )
        mean_before_ratio = (
            statistics.fmean(float(row["output_ratio_before"]) for row in successful)
            if successful else ""
        )
        mean_after_ratio = (
            statistics.fmean(float(row["output_ratio_after"]) for row in successful)
            if successful else ""
        )
        output_rows.append(
            {
                "variant": variant,
                "selected": len(rows),
                "changed_outputs": sum(
                    to_bool(row["output_changed"]) for row in successful
                ),
                "hallucinations_before": before_hall,
                "hallucinations_after": after_hall,
                "hallucination_reduction": before_hall - after_hall,
                "mean_mer_before": mean_before_mer,
                "mean_mer_after": mean_after_mer,
                "mean_mer_change": (
                    mean_after_mer - mean_before_mer if successful else ""
                ),
                "relative_mer_reduction": (
                    (mean_before_mer - mean_after_mer) / mean_before_mer
                    if successful and mean_before_mer
                    else ""
                ),
                "substitution_rate_after": (
                    sum(int(row["substitutions_after"]) for row in successful)
                    / total_units if total_units else ""
                ),
                "deletion_rate_after": (
                    sum(int(row["deletions_after"]) for row in successful)
                    / total_units if total_units else ""
                ),
                "insertion_rate_after": (
                    sum(int(row["insertions_after"]) for row in successful)
                    / total_units if total_units else ""
                ),
                "mean_output_ratio_before": mean_before_ratio,
                "mean_output_ratio_after": mean_after_ratio,
                "baseline_exact_matches": sum(
                    to_bool(row["baseline_exact_match"]) for row in successful
                ),
                "evidence_detected": sum(
                    to_bool(row["evidence_detected"]) for row in successful
                ),
                "loop_detected": sum(
                    to_bool(row["loop_detected"]) for row in successful
                ),
                "combined_triggered": sum(
                    to_bool(row["combined_triggered"]) for row in successful
                ),
                "normal_selected": len(normal_rows),
                "normal_changed_outputs": sum(
                    to_bool(row["output_changed"]) for row in normal_rows
                ),
                "normal_change_rate": (
                    sum(
                        to_bool(row["output_changed"])
                        for row in normal_rows
                    ) / len(normal_rows)
                    if normal_rows else ""
                ),
                "errors": len(rows) - len(successful),
            }
        )

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)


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

    scripts_dir = PACKAGE_DIR / "scripts"
    sys.path.insert(0, str(scripts_dir))
    from calculate_mer import normalize_text, _syn_normalize

    source_rows = choose_rows(read_csv(resolve_path(args.detail_csv)), args)
    if not source_rows:
        raise RuntimeError("No rows selected")

    output_dir = resolve_path(args.output_dir) / args.tag
    output_dir.mkdir(parents=True, exist_ok=False)
    detail_path = output_dir / "evidence_stop_detail.csv"
    summary_path = output_dir / "evidence_stop_summary.csv"
    metadata_path = output_dir / "metadata.json"

    calibration = calibrate_thresholds(
        resolve_path(args.clean_calibration_dir),
        args.window_size,
        np,
    )
    thresholds = {
        "duration_threshold": (
            args.duration_threshold
            if args.duration_threshold is not None
            else calibration["duration_threshold"]
        ),
        "token_confidence_threshold": (
            args.token_confidence_threshold
            if args.token_confidence_threshold is not None
            else calibration["token_confidence_threshold"]
        ),
        "alignment_threshold": (
            args.alignment_threshold
            if args.alignment_threshold is not None
            else calibration["alignment_threshold"]
        ),
    }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    load_kwargs = {"torch_dtype": dtype}
    processor_kwargs = {}
    if args.revision:
        load_kwargs["revision"] = args.revision
        processor_kwargs["revision"] = args.revision

    print(f"Device      : {device} (CUDA_VISIBLE_DEVICES={args.gpu})")
    print(f"Model       : {args.model} revision={args.revision}")
    print(f"Selected    : {len(source_rows)}")
    print(f"Output      : {output_dir}")
    print(f"Clean files : {calibration['clean_files']}")
    print(f"Clean windows: {calibration['clean_windows']}")
    print("Thresholds  :", thresholds)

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
                "method": "posthoc_three_metric_gated_exact_loop_truncation",
                "important_note": (
                    "This version validates output truncation after full generation; "
                    "it is not yet compute-saving online early stopping."
                ),
                "source_detail": str(resolve_path(args.detail_csv)),
                "model": args.model,
                "revision": args.revision,
                "transformers": transformers.__version__,
                "gpu": args.gpu,
                "selection": args.selection,
                "label": args.label,
                "sample_size": args.sample_size,
                "seed": args.seed,
                "thresholds": thresholds,
                "calibration": calibration,
                "window_size": args.window_size,
                "consecutive_windows": args.consecutive_windows,
                "minimum_tokens": args.minimum_tokens,
                "max_loop_ngram": args.max_loop_ngram,
                "loop_similarity": 1.0,
                "evidence_loop_max_gap": args.evidence_loop_max_gap,
                "forced_decoder_ids": forced,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    fieldnames = [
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
        "combined_triggered",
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
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for source_row in tqdm(source_rows, desc=args.tag):
            stem = source_row.get("stem", "")
            gt_text = source_row.get("gt_text", "")
            gt_chars = int(
                safe_float(
                    source_row.get("gt_chars"),
                    len(gt_text.replace(" ", "")),
                )
            )
            error = ""
            baseline_text = source_row.get("output_text", "")
            evidence_text = baseline_text
            exact_match = False
            evidence = None
            loop = None
            triggered = False
            rollback_token = None
            decision_token = None
            gap = None
            content_before = 0
            content_after = 0
            selected_heads = []
            runtime_generate = 0.0
            runtime_grounding = 0.0

            try:
                audio_path = resolve_path(source_row["package_file"])
                audio = load_mono_16k(audio_path, np, torchaudio)
                features, feature_attention_mask = prepare_inputs(
                    processor,
                    audio,
                    device,
                    dtype,
                )

                start = time.perf_counter()
                with torch.inference_mode():
                    sequences = model.generate(
                        input_features=features,
                        attention_mask=feature_attention_mask,
                        forced_decoder_ids=forced,
                        num_beams=1,
                        do_sample=False,
                    )
                if device == "cuda":
                    torch.cuda.synchronize()
                runtime_generate = time.perf_counter() - start

                baseline_text = tokenizer.decode(
                    sequences[0].tolist(),
                    skip_special_tokens=True,
                ).strip()
                exact_match = baseline_text == source_row.get("output_text", "").strip()

                if sequences.shape[1] < 2:
                    raise RuntimeError("generate() 未產生可分析 token")

                start = time.perf_counter()
                grounding = extract_grounding(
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
                if device == "cuda":
                    torch.cuda.synchronize()
                runtime_grounding = time.perf_counter() - start

                selected_heads = grounding["selected_heads"]
                content_before = len(grounding["content_token_ids"])
                content_after = content_before

                evidence = detect_evidence_risk(
                    grounding["token_rows"],
                    thresholds,
                    args.window_size,
                    args.consecutive_windows,
                    args.minimum_tokens,
                )
                loop = detect_exact_loop(
                    grounding["content_token_ids"],
                    args.max_loop_ngram,
                )

                if evidence is not None and loop is not None:
                    gap = abs(
                        evidence["decision_token"]
                        - loop["decision_token"]
                    )
                    triggered = gap <= args.evidence_loop_max_gap

                if triggered:
                    rollback_token = loop["onset_token"]
                    decision_token = max(
                        evidence["decision_token"],
                        loop["decision_token"],
                    )
                    truncated = truncate_at_content_onset(
                        sequences,
                        grounding["content_positions"],
                        rollback_token,
                    )
                    evidence_text = tokenizer.decode(
                        truncated[0].tolist(),
                        skip_special_tokens=True,
                    ).strip()
                    content_after = rollback_token
                else:
                    evidence_text = baseline_text

            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

            baseline_metrics = text_metrics(
                gt_text,
                baseline_text,
                gt_chars,
                jiwer,
                normalize_text,
                _syn_normalize,
            )

            variants = {
                "baseline": baseline_text,
                "three_metric_stop": evidence_text,
            }

            for variant, output_text in variants.items():
                after = text_metrics(
                    gt_text,
                    output_text,
                    gt_chars,
                    jiwer,
                    normalize_text,
                    _syn_normalize,
                )
                detail = {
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
                    "evidence_loop_gap": gap if gap is not None else "",
                    "combined_triggered": triggered,
                    "rollback_token": rollback_token if rollback_token is not None else "",
                    "decision_token": decision_token if decision_token is not None else "",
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
                    "content_tokens_before": content_before,
                    "content_tokens_after": (
                        content_before if variant == "baseline" else content_after
                    ),
                    "runtime_generate_s": runtime_generate,
                    "runtime_grounding_s": runtime_grounding,
                    "alignment_heads": ",".join(selected_heads),
                    "error": error,
                }
                writer.writerow(detail)
                detail_rows.append(detail)
            handle.flush()

    summarize(detail_rows, summary_path)
    print("\nSummary")
    print(summary_path.read_text(encoding="utf-8"))
    print(f"Detail : {detail_path}")
    print(f"Summary: {summary_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
