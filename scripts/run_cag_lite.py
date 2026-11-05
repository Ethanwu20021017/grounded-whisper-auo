"""
run_cag_lite.py

Grounded-Whisper 的第一版 Counterfactual Acoustic Grounding (CAG) 實驗。

流程：
  1. 使用與交接 baseline 相同的逐筆 greedy generate() 取得 token 序列。
  2. 固定相同 decoder token history，分別對原始音訊與反事實音訊做 teacher-forced forward。
  3. 計算 token distribution 的 KL、JS、原始 token log-probability drop 與 top-1 agreement。
  4. 逐筆附加寫入 CSV，支援中斷續跑與多 shard。

Attention-mask ablation：
  - legacy: 完全保留交接流程，不傳 audio attention mask。
  - mask:   processor 明確產生 audio attention mask，並同時傳入 generate() 與 teacher-forced forward。

預設反事實分支：
  - silence: 全靜音
  - shift:   向右平移 1 秒，空缺補 0
  - noise:   加入 0 dB Gaussian noise

使用位置：請將本檔放在 audio_package/scripts/，並從 audio_package/ 根目錄執行。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "openai/whisper-small"
DEFAULT_MANIFEST = PACKAGE_DIR / "manifests" / "hallucination_testset_manifest.csv"
DEFAULT_OUTPUT_DIR = PACKAGE_DIR / "cag_results"
GENERAL_DIR = PACKAGE_DIR / "general_testsets"
SR = 16000
RATIO_THRESHOLD = 2.0

GENERAL_REF_MAP = {
    "test1": "test1_ref.txt",
    "test2": "test2_ref.txt",
    "test3": "test1_ref.txt",
    "test4": "test2_ref.txt",
    "1hour": "test_1hour_ref.txt",
}

PERTURBATIONS = ("silence", "shift", "noise")

DETAIL_FIELDS = [
    "sample_key",
    "attention_mask_mode",
    "attention_mask_frames",
    "analysis_label",
    "dataset",
    "dataset_source",
    "package_file",
    "original_audio_filename",
    "stem",
    "noise_type",
    "snr_db",
    "noise_dur",
    "position",
    "gt_text",
    "output_text",
    "gt_chars",
    "output_chars",
    "output_ratio",
    "current_is_hallucination",
    "manifest_baseline_output_chars",
    "manifest_baseline_ratio",
    "mer",
    "mer_words",
    "mer_errors",
    "generated_token_count",
    "content_token_count",
    "audio_duration_s",
    "audio_peak",
    "audio_rms",
    "silence_kl_mean",
    "silence_kl_median",
    "silence_js_mean",
    "silence_target_logprob_drop_mean",
    "silence_top1_agreement",
    "shift_kl_mean",
    "shift_kl_median",
    "shift_js_mean",
    "shift_target_logprob_drop_mean",
    "shift_top1_agreement",
    "noise_kl_mean",
    "noise_kl_median",
    "noise_js_mean",
    "noise_target_logprob_drop_mean",
    "noise_top1_agreement",
    "cag_kl_mean",
    "cag_js_mean",
    "target_logprob_drop_mean",
    "top1_agreement_mean",
    "runtime_generate_s",
    "runtime_cag_s",
    "runtime_total_s",
    "error",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Grounded-Whisper CAG-lite：原始/反事實音訊 token distribution 比較"
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=None, help="Hugging Face model revision/commit；本機 checkpoint 可省略")
    parser.add_argument(
        "--dataset",
        default="hallucination",
        choices=["hallucination", "test1", "test2", "test3", "test4", "1hour"],
    )
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--tag", required=True, help="獨立結果目錄名稱")
    parser.add_argument("--limit", type=int, default=None, help="選樣後最多處理 N 筆")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--sample_size", type=int, default=None, help="固定 seed 隨機抽樣 N 筆")
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_id", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="跳過 detail CSV 已完成的 sample")
    parser.add_argument("--retry_errors", action="store_true", help="續跑時重新處理 error 非空的 sample")
    parser.add_argument(
        "--perturbations",
        nargs="+",
        default=list(PERTURBATIONS),
        choices=list(PERTURBATIONS),
    )
    parser.add_argument("--shift_seconds", type=float, default=1.0)
    parser.add_argument("--noise_snr_db", type=float, default=0.0)
    parser.add_argument(
        "--attention_mask_mode",
        default="legacy",
        choices=["legacy", "mask"],
        help="legacy=不傳 mask（重現舊流程）；mask=明確傳入 audio attention mask",
    )
    parser.add_argument("--save_token_details", action="store_true")
    return parser.parse_args()


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_reference(path: Path):
    refs = {}
    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            refs[parts[0]] = parts[1] if len(parts) > 1 else ""
    return refs


def reference_candidates(filename: str):
    path = Path(filename)
    candidates = [filename, path.stem]
    if filename.startswith("common_"):
        candidates.extend([filename[len("common_"):], path.stem[len("common_"):]])
    return candidates


def collect_hallucination_rows(manifest_path: Path):
    rows = []
    for row in read_csv(manifest_path):
        item = dict(row)
        item.update(
            {
                "analysis_label": 1,
                "dataset": "hallucination",
                "sample_key": row["package_file"],
            }
        )
        rows.append(item)
    return rows


def collect_general_rows(dataset: str):
    ref_path = GENERAL_DIR / "refs" / GENERAL_REF_MAP[dataset]
    refs = load_reference(ref_path)
    if dataset == "1hour":
        files = sorted((GENERAL_DIR / "q1_1hour").glob("*/*.wav"))
    else:
        files = sorted((GENERAL_DIR / dataset).glob("*.wav"))

    rows = []
    missing = []
    for audio_path in files:
        gt_text = None
        matched_key = None
        for candidate in reference_candidates(audio_path.name):
            if candidate in refs:
                matched_key = candidate
                gt_text = refs[candidate]
                break
        if gt_text is None:
            missing.append(audio_path.name)
            continue
        package_file = str(audio_path.relative_to(PACKAGE_DIR))
        rows.append(
            {
                "analysis_label": 0,
                "dataset": dataset,
                "dataset_source": f"control_{dataset}",
                "package_file": package_file,
                "original_audio_filename": audio_path.name,
                "stem": audio_path.stem,
                "noise_type": "",
                "snr_db": "",
                "noise_dur": "",
                "position": "",
                "baseline_output_chars": "",
                "baseline_ratio": "",
                "gt_text": gt_text,
                "reference_key": matched_key,
                "sample_key": package_file,
            }
        )
    if missing:
        print(f"WARNING: {dataset} 有 {len(missing)} 筆找不到 reference，已略過。前 5 筆：{missing[:5]}")
    return rows


def choose_rows(rows, args):
    chosen = list(rows)
    if args.sample_size is not None:
        if args.sample_size <= 0:
            raise ValueError("--sample_size 必須大於 0")
        rng = random.Random(args.seed)
        chosen = rng.sample(chosen, min(args.sample_size, len(chosen)))
        chosen.sort(key=lambda row: row["sample_key"])
    if args.offset:
        chosen = chosen[args.offset:]
    if args.limit is not None:
        chosen = chosen[: args.limit]
    if args.num_shards <= 0:
        raise ValueError("--num_shards 必須大於 0")
    if not 0 <= args.shard_id < args.num_shards:
        raise ValueError("--shard_id 必須介於 0 與 num_shards-1")
    return [row for index, row in enumerate(chosen) if index % args.num_shards == args.shard_id]


def load_mono_16k(path: Path, np, torchaudio):
    wav, sample_rate = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sample_rate != SR:
        wav = torchaudio.functional.resample(wav, sample_rate, SR)
    return wav.squeeze(0).numpy().astype(np.float32, copy=False)


def stable_seed(base_seed: int, sample_key: str, branch: str):
    payload = f"{base_seed}|{sample_key}|{branch}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") % (2**32)


def perturb_audio(audio, branch, args, np, sample_key):
    if branch == "silence":
        return np.zeros_like(audio)
    if branch == "shift":
        count = max(0, int(round(args.shift_seconds * SR)))
        if count == 0:
            return audio.copy()
        shifted = np.zeros_like(audio)
        if count < len(audio):
            shifted[count:] = audio[:-count]
        return shifted
    if branch == "noise":
        rng = np.random.default_rng(stable_seed(args.seed, sample_key, branch))
        signal_rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)) + 1e-12))
        noise_rms = signal_rms / (10.0 ** (args.noise_snr_db / 20.0))
        noise = rng.normal(0.0, max(noise_rms, 1e-6), size=audio.shape).astype(np.float32)
        return np.clip(audio + noise, -1.0, 1.0)
    raise ValueError(f"未知 perturbation: {branch}")


def synchronize(torch, device):
    if device == "cuda":
        torch.cuda.synchronize()


def prepare_audio_inputs(processor, audio, device, dtype, attention_mask_mode):
    processor_kwargs = {
        "sampling_rate": SR,
        "return_tensors": "pt",
    }
    if attention_mask_mode == "mask":
        processor_kwargs["return_attention_mask"] = True

    inputs = processor(audio, **processor_kwargs)
    input_features = inputs.input_features.to(device, dtype=dtype)
    attention_mask = None
    if attention_mask_mode == "mask":
        if "attention_mask" not in inputs:
            raise RuntimeError(
                "processor 沒有回傳 attention_mask；請確認 Whisper processor 與 Transformers 版本"
            )
        attention_mask = inputs.attention_mask.to(device=device)
        if attention_mask.ndim != 2:
            raise RuntimeError(
                f"attention_mask 維度應為 2，實際為 {tuple(attention_mask.shape)}"
            )
        if attention_mask.shape[-1] != input_features.shape[-1]:
            raise RuntimeError(
                "attention_mask 與 input_features 時間長度不一致："
                f"mask={attention_mask.shape[-1]}，features={input_features.shape[-1]}。"
                "請勿自行縮放，先確認 Transformers 版本是否為實驗指定版本。"
            )
    return input_features, attention_mask


def forward_log_probs(
    model,
    input_features,
    decoder_input_ids,
    torch,
    attention_mask=None,
):
    model_kwargs = {
        "input_features": input_features,
        "decoder_input_ids": decoder_input_ids,
        "use_cache": False,
        "return_dict": True,
    }
    if attention_mask is not None:
        model_kwargs["attention_mask"] = attention_mask
    output = model(
        **model_kwargs,
    )
    return torch.log_softmax(output.logits.float(), dim=-1)


def distribution_metrics(orig_log_probs, cf_log_probs, targets, positions, torch):
    pos = torch.tensor(positions, device=targets.device, dtype=torch.long)
    orig_lp = orig_log_probs[0, pos, :]
    cf_lp = cf_log_probs[0, pos, :]
    orig_p = orig_lp.exp()
    cf_p = cf_lp.exp()

    kl = (orig_p * (orig_lp - cf_lp)).sum(dim=-1)
    log_m = torch.logsumexp(torch.stack((orig_lp, cf_lp), dim=0), dim=0) - math.log(2.0)
    js = 0.5 * (orig_p * (orig_lp - log_m)).sum(dim=-1)
    js = js + 0.5 * (cf_p * (cf_lp - log_m)).sum(dim=-1)

    target_ids = targets[0, pos]
    row_ids = torch.arange(len(positions), device=targets.device)
    target_drop = orig_lp[row_ids, target_ids] - cf_lp[row_ids, target_ids]
    agreement = (orig_lp.argmax(dim=-1) == cf_lp.argmax(dim=-1)).float()

    return {
        "kl": kl.detach().cpu().tolist(),
        "js": js.detach().cpu().tolist(),
        "target_logprob_drop": target_drop.detach().cpu().tolist(),
        "top1_agreement": agreement.detach().cpu().tolist(),
    }


def mean_or_blank(values):
    return statistics.fmean(values) if values else ""


def median_or_blank(values):
    return statistics.median(values) if values else ""


def compute_mer(gt_text, hyp_text, jiwer, normalize_text, syn_normalize):
    ref = syn_normalize(normalize_text(gt_text or ""))
    hyp = syn_normalize(normalize_text(hyp_text or ""))
    if hasattr(jiwer, "compute_measures"):
        result = jiwer.compute_measures(ref, hyp)
        substitutions = result["substitutions"]
        deletions = result["deletions"]
        insertions = result["insertions"]
    else:
        result = jiwer.process_words(ref, hyp)
        substitutions = result.substitutions
        deletions = result.deletions
        insertions = result.insertions
    words = len(ref.split())
    errors = substitutions + deletions + insertions
    return errors / words if words else 0.0, words, errors


def float_or_blank(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return ""


def int_or_zero(value):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def read_processed(detail_path: Path, retry_errors: bool):
    if not detail_path.exists():
        return set()
    completed = set()
    with detail_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if retry_errors and row.get("error"):
                continue
            completed.add(row["sample_key"])
    return completed


def write_metadata(path: Path, metadata: dict, resume: bool):
    comparable_keys = [
        "model",
        "revision",
        "dataset",
        "seed",
        "perturbations",
        "shift_seconds",
        "noise_snr_db",
        "attention_mask_mode",
        "num_shards",
        "shard_id",
    ]
    if path.exists() and resume:
        previous = json.loads(path.read_text(encoding="utf-8"))
        mismatches = [key for key in comparable_keys if previous.get(key) != metadata.get(key)]
        if mismatches:
            raise RuntimeError(f"續跑設定與既有 metadata 不一致：{mismatches}；請改用新的 --tag")
        return
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def make_empty_row(source_row, args):
    return {
        "sample_key": source_row["sample_key"],
        "attention_mask_mode": args.attention_mask_mode,
        "analysis_label": source_row.get("analysis_label", ""),
        "dataset": source_row.get("dataset", args.dataset),
        "dataset_source": source_row.get("dataset_source", ""),
        "package_file": source_row.get("package_file", ""),
        "original_audio_filename": source_row.get("original_audio_filename", ""),
        "stem": source_row.get("stem", ""),
        "noise_type": source_row.get("noise_type", ""),
        "snr_db": source_row.get("snr_db", ""),
        "noise_dur": source_row.get("noise_dur", ""),
        "position": source_row.get("position", ""),
        "gt_text": source_row.get("gt_text", ""),
        "manifest_baseline_output_chars": source_row.get("baseline_output_chars", ""),
        "manifest_baseline_ratio": source_row.get("baseline_ratio", ""),
        **{field: "" for field in DETAIL_FIELDS if field not in {
            "sample_key", "attention_mask_mode", "analysis_label", "dataset", "dataset_source", "package_file",
            "original_audio_filename", "stem", "noise_type", "snr_db", "noise_dur",
            "position", "gt_text", "manifest_baseline_output_chars", "manifest_baseline_ratio"
        }},
    }


def summarize_detail(detail_path: Path, summary_path: Path):
    rows = read_csv(detail_path)
    groups = {}
    for row in rows:
        if row.get("error"):
            continue
        groups.setdefault(row.get("dataset_source", "unknown"), []).append(row)
    fields = [
        "dataset_source", "successful", "errors", "current_hallucination_rate",
        "mean_output_ratio", "mean_mer", "mean_cag_kl", "mean_cag_js",
        "mean_target_logprob_drop", "mean_top1_agreement", "mean_runtime_total_s",
    ]
    all_sources = sorted({row.get("dataset_source", "unknown") for row in rows})
    output = []
    for source in ["all"] + all_sources:
        selected = [row for row in rows if source == "all" or row.get("dataset_source") == source]
        success = [row for row in selected if not row.get("error")]
        def avg(column):
            values = [float(row[column]) for row in success if row.get(column) not in (None, "")]
            return statistics.fmean(values) if values else ""
        hallucination = [row for row in success if str(row.get("current_is_hallucination", "")).lower() == "true"]
        output.append({
            "dataset_source": source,
            "successful": len(success),
            "errors": len(selected) - len(success),
            "current_hallucination_rate": len(hallucination) / len(success) if success else "",
            "mean_output_ratio": avg("output_ratio"),
            "mean_mer": avg("mer"),
            "mean_cag_kl": avg("cag_kl_mean"),
            "mean_cag_js": avg("cag_js_mean"),
            "mean_target_logprob_drop": avg("target_logprob_drop_mean"),
            "mean_top1_agreement": avg("top1_agreement_mean"),
            "mean_runtime_total_s": avg("runtime_total_s"),
        })
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)


def main():
    args = parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import jiwer
    import numpy as np
    import torch
    import torchaudio
    import transformers
    from tqdm import tqdm
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    try:
        from calculate_mer import normalize_text, _syn_normalize
    except ImportError as exc:
        raise RuntimeError("請將 run_cag_lite.py 放在 audio_package/scripts/，與 calculate_mer.py 同層") from exc

    if args.dataset == "hallucination":
        all_rows = collect_hallucination_rows(Path(args.manifest))
    else:
        all_rows = collect_general_rows(args.dataset)
    rows = choose_rows(all_rows, args)
    if not rows:
        raise RuntimeError("沒有可處理的資料，請檢查資料路徑、reference 與抽樣參數")

    output_dir = Path(args.output_dir) / args.tag
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_shard{args.shard_id:02d}-of-{args.num_shards:02d}" if args.num_shards > 1 else ""
    detail_path = output_dir / f"cag_detail{suffix}.csv"
    summary_path = output_dir / f"cag_summary{suffix}.csv"
    token_path = output_dir / f"cag_token_detail{suffix}.jsonl"
    metadata_path = output_dir / f"metadata{suffix}.json"

    if detail_path.exists() and not args.resume:
        raise RuntimeError(f"結果已存在：{detail_path}。若要續跑請加 --resume；不同設定請改用新的 --tag")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model_kwargs = {"torch_dtype": dtype}
    processor_kwargs = {}
    if args.revision:
        model_kwargs["revision"] = args.revision
        processor_kwargs["revision"] = args.revision

    print(f"Device : {device} (CUDA_VISIBLE_DEVICES={args.gpu})")
    print(f"Model  : {args.model} revision={args.revision or 'default'}")
    print(f"Dataset: {args.dataset}  selected={len(rows)}  shard={args.shard_id}/{args.num_shards}")
    print(f"Branches: {', '.join(args.perturbations)}")
    print(f"Attention mask: {args.attention_mask_mode}")
    print(f"Output : {output_dir}")

    processor = AutoProcessor.from_pretrained(args.model, **processor_kwargs)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, **model_kwargs).to(device)
    model.eval()

    vocab = processor.tokenizer.get_vocab()
    forced = [[1, vocab["<|zh|>"]], [2, vocab["<|transcribe|>"]]]
    model_commit = getattr(model.config, "_commit_hash", None)
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": Path(__file__).name,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchaudio": torchaudio.__version__,
        "transformers": transformers.__version__,
        "jiwer": getattr(jiwer, "__version__", "unknown"),
        "model": args.model,
        "revision": args.revision,
        "resolved_model_commit": model_commit,
        "dataset": args.dataset,
        "seed": args.seed,
        "sample_size": args.sample_size,
        "limit": args.limit,
        "offset": args.offset,
        "perturbations": args.perturbations,
        "shift_seconds": args.shift_seconds,
        "noise_snr_db": args.noise_snr_db,
        "attention_mask_mode": args.attention_mask_mode,
        "num_shards": args.num_shards,
        "shard_id": args.shard_id,
        "forced_decoder_ids": forced,
        "num_beams": 1,
        "do_sample": False,
        "ratio_threshold": RATIO_THRESHOLD,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
    }
    write_metadata(metadata_path, metadata, args.resume)

    processed = read_processed(detail_path, args.retry_errors) if args.resume else set()
    rows = [row for row in rows if row["sample_key"] not in processed]
    print(f"Resume : 已完成 {len(processed)} 筆，本次剩餘 {len(rows)} 筆")

    special_ids = set(processor.tokenizer.all_special_ids)
    timestamp_begin = processor.tokenizer.convert_tokens_to_ids("<|0.00|>")
    new_file = not detail_path.exists() or detail_path.stat().st_size == 0
    detail_handle = detail_path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(detail_handle, fieldnames=DETAIL_FIELDS)
    if new_file:
        writer.writeheader()
        detail_handle.flush()

    token_handle = token_path.open("a", encoding="utf-8") if args.save_token_details else None

    try:
        for source_row in tqdm(rows, desc=args.tag):
            total_start = time.perf_counter()
            result = make_empty_row(source_row, args)
            audio_path = PACKAGE_DIR / source_row["package_file"]
            try:
                audio = load_mono_16k(audio_path, np, torchaudio)
                result["audio_duration_s"] = len(audio) / SR
                result["audio_peak"] = float(np.max(np.abs(audio))) if len(audio) else 0.0
                result["audio_rms"] = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) if len(audio) else 0.0

                original_features, original_attention_mask = prepare_audio_inputs(
                    processor,
                    audio,
                    device,
                    dtype,
                    args.attention_mask_mode,
                )
                if original_attention_mask is not None:
                    result["attention_mask_frames"] = int(original_attention_mask.sum().item())

                synchronize(torch, device)
                generate_start = time.perf_counter()
                with torch.inference_mode():
                    generate_kwargs = {
                        "input_features": original_features,
                        "forced_decoder_ids": forced,
                        "num_beams": 1,
                        "do_sample": False,
                    }
                    if original_attention_mask is not None:
                        generate_kwargs["attention_mask"] = original_attention_mask
                    sequences = model.generate(**generate_kwargs)
                synchronize(torch, device)
                result["runtime_generate_s"] = time.perf_counter() - generate_start

                output_text = processor.tokenizer.decode(
                    sequences[0].tolist(), skip_special_tokens=True
                ).strip()
                result["output_text"] = output_text
                result["generated_token_count"] = int(sequences.shape[1])
                gt_text = source_row.get("gt_text", "")
                gt_chars = len(gt_text.replace(" ", ""))
                if source_row.get("gt_chars"):
                    gt_chars = int_or_zero(source_row["gt_chars"])
                output_chars = len(output_text.replace(" ", ""))
                ratio = output_chars / max(gt_chars, 1)
                result["gt_chars"] = gt_chars
                result["output_chars"] = output_chars
                result["output_ratio"] = ratio
                result["current_is_hallucination"] = ratio > RATIO_THRESHOLD
                mer, mer_words, mer_errors = compute_mer(
                    gt_text, output_text, jiwer, normalize_text, _syn_normalize
                )
                result["mer"] = mer
                result["mer_words"] = mer_words
                result["mer_errors"] = mer_errors

                if sequences.shape[1] < 2:
                    raise RuntimeError("generate() 未產生可比較的 decoder token")
                decoder_input_ids = sequences[:, :-1]
                targets = sequences[:, 1:]
                positions = []
                for index, token_id in enumerate(targets[0].tolist()):
                    is_timestamp = timestamp_begin is not None and timestamp_begin >= 0 and token_id >= timestamp_begin
                    if token_id not in special_ids and not is_timestamp:
                        positions.append(index)
                if not positions:
                    raise RuntimeError("輸出沒有可比較的內容 token（可能為空轉錄）")
                result["content_token_count"] = len(positions)

                synchronize(torch, device)
                cag_start = time.perf_counter()
                with torch.inference_mode():
                    original_log_probs = forward_log_probs(
                        model,
                        original_features,
                        decoder_input_ids,
                        torch,
                        attention_mask=original_attention_mask,
                    )

                    branch_means = {"kl": [], "js": [], "target_logprob_drop": [], "top1_agreement": []}
                    token_record = {
                        "sample_key": source_row["sample_key"],
                        "attention_mask_mode": args.attention_mask_mode,
                        "output_text": output_text,
                        "token_ids": [targets[0, pos].item() for pos in positions],
                        "tokens": [processor.tokenizer.decode([targets[0, pos].item()]) for pos in positions],
                        "branches": {},
                    }
                    for branch in args.perturbations:
                        counterfactual = perturb_audio(audio, branch, args, np, source_row["sample_key"])
                        cf_features, cf_attention_mask = prepare_audio_inputs(
                            processor,
                            counterfactual,
                            device,
                            dtype,
                            args.attention_mask_mode,
                        )
                        cf_log_probs = forward_log_probs(
                            model,
                            cf_features,
                            decoder_input_ids,
                            torch,
                            attention_mask=cf_attention_mask,
                        )
                        metrics = distribution_metrics(
                            original_log_probs, cf_log_probs, targets, positions, torch
                        )
                        result[f"{branch}_kl_mean"] = mean_or_blank(metrics["kl"])
                        result[f"{branch}_kl_median"] = median_or_blank(metrics["kl"])
                        result[f"{branch}_js_mean"] = mean_or_blank(metrics["js"])
                        result[f"{branch}_target_logprob_drop_mean"] = mean_or_blank(metrics["target_logprob_drop"])
                        result[f"{branch}_top1_agreement"] = mean_or_blank(metrics["top1_agreement"])
                        for metric_name in branch_means:
                            branch_means[metric_name].append(mean_or_blank(metrics[metric_name]))
                        if token_handle is not None:
                            token_record["branches"][branch] = metrics
                        del cf_log_probs, cf_features, cf_attention_mask

                    result["cag_kl_mean"] = mean_or_blank(branch_means["kl"])
                    result["cag_js_mean"] = mean_or_blank(branch_means["js"])
                    result["target_logprob_drop_mean"] = mean_or_blank(branch_means["target_logprob_drop"])
                    result["top1_agreement_mean"] = mean_or_blank(branch_means["top1_agreement"])
                    if token_handle is not None:
                        token_handle.write(json.dumps(token_record, ensure_ascii=False) + "\n")
                        token_handle.flush()
                synchronize(torch, device)
                result["runtime_cag_s"] = time.perf_counter() - cag_start

            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"

            result["runtime_total_s"] = time.perf_counter() - total_start
            writer.writerow({field: result.get(field, "") for field in DETAIL_FIELDS})
            detail_handle.flush()
    finally:
        detail_handle.close()
        if token_handle is not None:
            token_handle.close()

    summarize_detail(detail_path, summary_path)
    print(f"\nDetail : {detail_path}")
    print(f"Summary: {summary_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
