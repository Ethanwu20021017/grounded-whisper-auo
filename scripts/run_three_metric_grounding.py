"""Extract token-level acoustic grounding signals from the original Whisper audio."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parents[1]
SR = 16000
DEFAULT_MODEL = "openai/whisper-small"
DEFAULT_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Whisper 原始音訊 token log-probability 與 cross-attention 分析"
    )
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument(
        "--detail_csv",
        default="cag_results/cag_attention_mask_test3_full/cag_detail.csv",
    )
    parser.add_argument("--stem", required=True)
    parser.add_argument(
        "--output_dir",
        default="token_grounding_results",
    )
    parser.add_argument("--tag", required=True)
    parser.add_argument("--median_width", type=int, default=7)
    return parser.parse_args()


def resolve_path(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else PACKAGE_DIR / path


def load_selected_row(detail_path: Path, stem: str):
    with detail_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    matches = [
        row
        for row in rows
        if row.get("stem") == stem and not row.get("error", "").strip()
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"stem={stem!r} 應恰好對應 1 筆資料，實際找到 {len(matches)} 筆"
        )
    return matches[0]


def load_mono_16k(path: Path, torch, torchaudio):
    waveform, sample_rate = torchaudio.load(str(path))
    if waveform.ndim == 2:
        waveform = waveform.mean(dim=0)
    else:
        waveform = waveform.reshape(-1)
    if sample_rate != SR:
        waveform = torchaudio.functional.resample(waveform, sample_rate, SR)
    return waveform.detach().cpu().float().numpy()


def prepare_audio_inputs(processor, audio, device, dtype):
    inputs = processor(
        audio,
        sampling_rate=SR,
        return_tensors="pt",
        return_attention_mask=True,
    )
    input_features = inputs.input_features.to(device=device, dtype=dtype)
    attention_mask = inputs.attention_mask.to(device=device)
    return input_features, attention_mask


def median_filter_time(matrix, width, np):
    if width <= 1:
        return matrix
    if width % 2 == 0:
        raise ValueError("median_width 必須是奇數")
    radius = width // 2
    padded = np.pad(matrix, ((0, 0), (radius, radius)), mode="edge")
    windows = [padded[:, offset : offset + matrix.shape[1]] for offset in range(width)]
    return np.median(np.stack(windows, axis=0), axis=0)


def global_dtw(matrix, np):
    """Standard DTW. Returns one representative encoder frame per token."""
    token_count, frame_count = matrix.shape
    if token_count == 0 or frame_count == 0:
        return []

    cost = -np.log(np.clip(matrix, 1e-12, None)).astype(np.float32)
    accumulated = np.full((token_count, frame_count), np.inf, dtype=np.float32)
    back = np.zeros((token_count, frame_count), dtype=np.int8)
    accumulated[0, 0] = cost[0, 0]

    for t in range(token_count):
        for f in range(frame_count):
            if t == 0 and f == 0:
                continue
            choices = []
            if t > 0 and f > 0:
                choices.append((accumulated[t - 1, f - 1], 0))
            if t > 0:
                choices.append((accumulated[t - 1, f], 1))
            if f > 0:
                choices.append((accumulated[t, f - 1], 2))
            best_value, move = min(choices, key=lambda item: item[0])
            accumulated[t, f] = cost[t, f] + best_value
            back[t, f] = move

    t = token_count - 1
    f = frame_count - 1
    path = []
    while True:
        path.append((t, f))
        if t == 0 and f == 0:
            break
        move = int(back[t, f])
        if move == 0:
            t -= 1
            f -= 1
        elif move == 1:
            t -= 1
        else:
            f -= 1
    path.reverse()

    frames_by_token = [[] for _ in range(token_count)]
    for token_index, frame_index in path:
        frames_by_token[token_index].append(frame_index)
    return [
        int(round(float(np.median(frames)))) if frames else 0
        for frames in frames_by_token
    ]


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

    stacked = torch.stack(selected, dim=0)
    return stacked.mean(dim=0), selected_names


def safe_float(value):
    return float(value) if math.isfinite(float(value)) else None


def save_plots(output_dir, stem, attention, rows, audio_duration, np):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    token_count, frame_count = attention.shape
    extent = [0.0, audio_duration, token_count, 0]

    fig, ax = plt.subplots(figsize=(14, 8))
    image = ax.imshow(
        attention,
        aspect="auto",
        interpolation="nearest",
        cmap="magma",
        extent=extent,
    )
    ax.plot(
        [row["dtw_time_s"] for row in rows],
        [row["content_index"] + 0.5 for row in rows],
        color="#27d3ff",
        linewidth=1.2,
        label="DTW path",
    )
    ax.set_xlabel("Audio time (s)")
    ax.set_ylabel("Generated content token index")
    ax.set_title(f"Token-audio cross-attention: {stem}")
    ax.legend(loc="upper right")
    fig.colorbar(image, ax=ax, label="Normalized attention")
    fig.tight_layout()
    fig.savefig(output_dir / "attention_heatmap.png", dpi=180)
    plt.close(fig)

    indices = np.arange(token_count)
    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True)
    axes[0].plot(indices, [row["token_logprob"] for row in rows], color="#245b8a")
    axes[0].set_ylabel("Log probability")
    axes[0].grid(alpha=0.25)

    axes[1].plot(indices, [row["peak_time_s"] for row in rows], label="Raw peak", alpha=0.7)
    axes[1].plot(indices, [row["expected_time_s"] for row in rows], label="Expected time", alpha=0.8)
    axes[1].plot(indices, [row["dtw_time_s"] for row in rows], label="DTW", linewidth=1.5)
    axes[1].set_ylabel("Audio time (s)")
    axes[1].legend(ncol=3)
    axes[1].grid(alpha=0.25)

    axes[2].plot(indices, [row["attention_entropy_norm"] for row in rows], color="#8f4a76")
    axes[2].set_ylabel("Attention entropy")
    axes[2].set_ylim(0, 1.05)
    axes[2].grid(alpha=0.25)

    axes[3].plot(indices, [row["max_attention"] for row in rows], color="#b26413")
    axes[3].set_ylabel("Max attention")
    axes[3].set_xlabel("Generated content token index")
    axes[3].grid(alpha=0.25)

    fig.suptitle(f"Grounding signals: {stem}")
    fig.tight_layout()
    fig.savefig(output_dir / "token_grounding_signals.png", dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    import numpy as np
    import torch
    import torchaudio
    import transformers
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    detail_path = resolve_path(args.detail_csv)
    output_dir = resolve_path(args.output_dir) / args.tag
    output_dir.mkdir(parents=True, exist_ok=True)

    source_row = load_selected_row(detail_path, args.stem)
    audio_path = resolve_path(source_row["package_file"])
    if not audio_path.exists():
        raise FileNotFoundError(audio_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model_kwargs = {"torch_dtype": dtype}
    processor_kwargs = {}
    if args.revision:
        model_kwargs["revision"] = args.revision
        processor_kwargs["revision"] = args.revision

    print(f"Device : {device} (CUDA_VISIBLE_DEVICES={args.gpu})")
    print(f"Model  : {args.model} revision={args.revision}")
    print(f"Stem   : {args.stem}")
    print(f"Audio  : {audio_path}")
    print(f"Output : {output_dir}")

    processor = AutoProcessor.from_pretrained(args.model, **processor_kwargs)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, **model_kwargs).to(device)
    model.eval()

    tokenizer = processor.tokenizer
    vocab = tokenizer.get_vocab()
    forced = [[1, vocab["<|zh|>"]], [2, vocab["<|transcribe|>"]]]
    special_ids = set(tokenizer.all_special_ids)
    timestamp_begin = tokenizer.convert_tokens_to_ids("<|0.00|>")

    audio = load_mono_16k(audio_path, torch, torchaudio)
    audio_duration = len(audio) / SR
    input_features, attention_mask = prepare_audio_inputs(
        processor, audio, device, dtype
    )

    with torch.inference_mode():
        sequences = model.generate(
            input_features=input_features,
            attention_mask=attention_mask,
            forced_decoder_ids=forced,
            num_beams=1,
            do_sample=False,
        )

    output_text = tokenizer.decode(
        sequences[0].tolist(), skip_special_tokens=True
    ).strip()
    expected_text = source_row["output_text"].strip()
    exact_match = output_text == expected_text

    print(f"Generated tokens : {sequences.shape[1]}")
    print(f"Audio duration   : {audio_duration:.3f}s")
    print(f"Baseline match   : {exact_match}")
    if not exact_match:
        print("WARNING：重新生成文字與 cag_detail.csv 不完全相同")
        print("CSV output：", expected_text[:300])
        print("New output：", output_text[:300])

    if sequences.shape[1] < 2:
        raise RuntimeError("generate() 未產生可分析 token")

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
        raise RuntimeError(
            "模型沒有回傳 cross_attentions；需檢查 attention implementation"
        )

    # 指標二：Token 機率分布信心
    #
    # confidence = 1 - normalized entropy
    #
    # 越接近 1：機率集中，模型對少數 token 很有信心。
    # 越接近 0：機率分散，模型仍在多個 token 之間猶豫。
    log_probs = torch.log_softmax(
        outputs.logits.float(),
        dim=-1,
    )
    token_probs_all = log_probs.exp()

    target_log_probs = (
        log_probs
        .gather(-1, targets.unsqueeze(-1))
        .squeeze(-1)[0]
    )

    vocab_size = int(outputs.logits.shape[-1])
    vocab_log_size = max(
        math.log(max(vocab_size, 2)),
        1e-12,
    )

    distribution_entropy_all = -(
        token_probs_all * log_probs
    ).sum(dim=-1)

    distribution_entropy_norm_all = (
        distribution_entropy_all / vocab_log_size
    )

    distribution_confidence_all = (
        1.0 - distribution_entropy_norm_all
    )

    top2_probabilities_all = torch.topk(
        token_probs_all,
        k=2,
        dim=-1,
    ).values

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
    filtered_attention = median_filter_time(attention_np, args.median_width, np)
    filtered_attention = filtered_attention / np.clip(
        filtered_attention.sum(axis=1, keepdims=True), 1e-12, None
    )

    dtw_frames = global_dtw(filtered_attention, np)
    frame_times = np.arange(encoder_frames, dtype=np.float32) * 0.02
    max_time = min(audio_duration, encoder_frames * 0.02)

    rows = []
    previous_expected = None
    previous_dtw = None

    for content_index, (position, dtw_frame) in enumerate(zip(positions, dtw_frames)):
        token_id = int(targets[0, position].item())
        weights = attention_np[content_index]
        peak_frame = int(weights.argmax())
        expected_frame = float((weights * np.arange(encoder_frames)).sum())
        entropy = float(-(weights * np.log(np.clip(weights, 1e-12, None))).sum())
        entropy_norm = entropy / max(math.log(max(encoder_frames, 2)), 1e-12)
        expected_time = min(expected_frame * 0.02, max_time)
        peak_time = min(peak_frame * 0.02, max_time)
        dtw_time = min(dtw_frame * 0.02, max_time)

        # 指標二：取出目前 token 的分布信心。
        distribution_entropy = float(
            distribution_entropy_all[0, position].item()
        )
        distribution_entropy_norm = float(
            distribution_entropy_norm_all[
                0,
                position,
            ].item()
        )
        distribution_confidence = float(
            distribution_confidence_all[
                0,
                position,
            ].item()
        )

        top1_probability = float(
            top2_probabilities_all[
                0,
                position,
                0,
            ].item()
        )
        top2_probability = float(
            top2_probabilities_all[
                0,
                position,
                1,
            ].item()
        )
        probability_margin = (
            top1_probability - top2_probability
        )

        # 指標三：Token-audio 對齊信心。
        #
        # 將 attention peak 前後各 2 個 encoder frames
        # 的 attention mass 加總。
        # 每個 frame 約 20 ms，因此總範圍約為 100 ms。
        alignment_radius_frames = 2

        alignment_left = max(
            0,
            peak_frame - alignment_radius_frames,
        )
        alignment_right = min(
            encoder_frames,
            peak_frame + alignment_radius_frames + 1,
        )

        alignment_confidence = float(
            weights[
                alignment_left:alignment_right
            ].sum()
        )

        rows.append(
            {
                "stem": args.stem,
                "content_index": content_index,
                "sequence_target_position": position,
                "token_id": token_id,
                "token_raw": tokenizer.convert_ids_to_tokens(token_id),
                "token_text": tokenizer.decode([token_id]),
                "token_logprob": safe_float(target_log_probs[position].item()),
                "token_probability": safe_float(
                    math.exp(target_log_probs[position].item())
                ),
                "token_distribution_entropy": (
                    distribution_entropy
                ),
                "token_distribution_entropy_norm": (
                    distribution_entropy_norm
                ),
                "token_distribution_confidence": (
                    distribution_confidence
                ),
                "token_top1_probability": (
                    top1_probability
                ),
                "token_top2_probability": (
                    top2_probability
                ),
                "token_probability_margin": (
                    probability_margin
                ),
                "peak_frame": peak_frame,
                "peak_time_s": peak_time,
                "expected_frame": expected_frame,
                "expected_time_s": expected_time,
                "expected_time_delta_s": ""
                if previous_expected is None
                else expected_time - previous_expected,
                "dtw_frame": dtw_frame,
                "dtw_time_s": dtw_time,
                "dtw_time_delta_s": ""
                if previous_dtw is None
                else dtw_time - previous_dtw,
                "attention_entropy": entropy,
                "attention_entropy_norm": entropy_norm,
                "max_attention": float(weights.max()),
                "alignment_radius_frames": (
                    alignment_radius_frames
                ),
                "alignment_confidence": (
                    alignment_confidence
                ),
                "duration_window_size": "",
                "duration_progress_s": "",
                "duration_span_s": "",
                "duration_span_ratio": "",
            }
        )
        previous_expected = expected_time
        previous_dtw = dtw_time

    # 指標一：音訊前進長度
    #
    # 每次觀察最近 8 個 token：
    # 1. duration_progress_s：
    #    最後 token 的對齊時間減去第一個 token。
    # 2. duration_span_s：
    #    window 內最晚時間減去最早時間。
    #
    # 如果文字持續增加，但音訊涵蓋長度非常短，
    # 代表模型可能沒有繼續取得新的音訊證據。
    duration_window_size = 8

    for end_index in range(len(rows)):
        start_index = (
            end_index - duration_window_size + 1
        )

        if start_index < 0:
            continue

        window_rows = rows[
            start_index:end_index + 1
        ]

        window_times = [
            float(row["expected_time_s"])
            for row in window_rows
        ]

        duration_progress = (
            window_times[-1] - window_times[0]
        )
        duration_span = (
            max(window_times) - min(window_times)
        )

        rows[end_index]["duration_window_size"] = (
            duration_window_size
        )
        rows[end_index]["duration_progress_s"] = (
            duration_progress
        )
        rows[end_index]["duration_span_s"] = (
            duration_span
        )
        rows[end_index]["duration_span_ratio"] = (
            duration_span
            / max(audio_duration, 1e-12)
        )

    token_csv = output_dir / "token_metrics.csv"
    with token_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    np.save(output_dir / "attention_matrix.npy", attention_np)
    save_plots(output_dir, args.stem, attention_np, rows, max_time, np)

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": Path(__file__).name,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchaudio": torchaudio.__version__,
        "transformers": transformers.__version__,
        "model": args.model,
        "revision": args.revision,
        "stem": args.stem,
        "audio_path": str(audio_path),
        "audio_duration_s": audio_duration,
        "feature_valid_frames": feature_frames,
        "encoder_valid_frames": encoder_frames,
        "generated_sequence_tokens": int(sequences.shape[1]),
        "content_tokens": len(rows),
        "output_text": output_text,
        "expected_output_text": expected_text,
        "baseline_exact_match": exact_match,
        "cross_attention_layers": len(outputs.cross_attentions),
        "cross_attention_shape_per_layer": list(outputs.cross_attentions[0].shape),
        "alignment_heads_used": selected_heads,
        "median_filter_width": args.median_width,
        "forced_decoder_ids": forced,
        "note": (
            "Global DTW 強制單調且覆蓋整段音訊；幻覺停滯判斷仍須同時查看 "
            "raw peak、expected time、entropy 與 token repetition。"
        ),
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    preview_path = output_dir / "token_preview.txt"
    with preview_path.open("w", encoding="utf-8") as f:
        f.write(f"Stem: {args.stem}\n")
        f.write(f"Audio: {audio_path}\n")
        f.write(f"Baseline exact match: {exact_match}\n")
        f.write(f"Audio duration: {audio_duration:.3f}s\n")
        f.write(f"Content tokens: {len(rows)}\n")
        f.write(f"Cross-attention shape: {list(outputs.cross_attentions[0].shape)}\n")
        f.write(f"Alignment heads: {', '.join(selected_heads)}\n")
        f.write("\nGenerated output:\n")
        f.write(output_text + "\n\n")
        f.write("First 30 content tokens:\n")
        for row in rows[:30]:
            f.write(
                f"{row['content_index']:03d} "
                f"{row['token_text']!r:<16} "
                f"logp={row['token_logprob']:.4f} "
                f"peak={row['peak_time_s']:.2f}s "
                f"expected={row['expected_time_s']:.2f}s "
                f"dtw={row['dtw_time_s']:.2f}s "
                f"entropy={row['attention_entropy_norm']:.4f}\n"
            )
        f.write("\nLast 30 content tokens:\n")
        for row in rows[-30:]:
            f.write(
                f"{row['content_index']:03d} "
                f"{row['token_text']!r:<16} "
                f"logp={row['token_logprob']:.4f} "
                f"peak={row['peak_time_s']:.2f}s "
                f"expected={row['expected_time_s']:.2f}s "
                f"dtw={row['dtw_time_s']:.2f}s "
                f"entropy={row['attention_entropy_norm']:.4f}\n"
            )

    print("Baseline exact match :", exact_match)
    print("Content tokens       :", len(rows))
    print("Cross-attention shape:", list(outputs.cross_attentions[0].shape))
    print("Alignment heads used :", len(selected_heads))
    print("Token CSV            :", token_csv)
    print("Preview              :", preview_path)
    print("Heatmap              :", output_dir / "attention_heatmap.png")
    print("Signals              :", output_dir / "token_grounding_signals.png")


if __name__ == "__main__":
    main()
