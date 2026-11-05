"""
run_hallucination_test.py
對 audio_package/hallucination_testset/ 內的整合幻覺測試集跑 Whisper 推論，
並用 output_chars / gt_chars > 2.0 計算 hallucination rate。
若 manifest 有 gt_text，也會同時計算 MER。

注意：幻覺條件原本是用逐筆 Whisper generate 篩出來的，因此本腳本也固定逐筆
generate。

Usage:
  cd /path/to/audio_package
  python -u scripts/run_hallucination_test.py --gpu 0
  python -u scripts/run_hallucination_test.py \
      --gpu 0 --model ../../checkpoints/whisper-small-head06-10ep/checkpoint-epoch05 \
      --tag head06_ep05
"""

import argparse
import csv
from pathlib import Path
import os
import jiwer

from calculate_mer import normalize_text, _syn_normalize


PACKAGE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "openai/whisper-small"
DEFAULT_MANIFEST = PACKAGE_DIR / "manifests" / "hallucination_testset_manifest.csv"
DEFAULT_OUTPUT_DIR = PACKAGE_DIR / "hallucination_results"
SR = 16000
RATIO_THRESHOLD = 2.0


def read_manifest(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_mono_16k(path):
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav.squeeze().numpy().astype(np.float32)


def compute_mer(gt_text, hyp_text):
    ref = _syn_normalize(normalize_text(gt_text or ""))
    hyp = _syn_normalize(normalize_text(hyp_text or ""))
    # jiwer <= 3.x 使用 compute_measures；jiwer >= 4.x 改為 process_words。
    if hasattr(jiwer, "compute_measures"):
        measures = jiwer.compute_measures(ref, hyp)
        substitutions = measures["substitutions"]
        deletions = measures["deletions"]
        insertions = measures["insertions"]
    else:
        measures = jiwer.process_words(ref, hyp)
        substitutions = measures.substitutions
        deletions = measures.deletions
        insertions = measures.insertions
    words = len(ref.split())
    errors = substitutions + deletions + insertions
    mer = errors / words if words else 0.0
    return {
        "mer": mer,
        "words": words,
        "errors": errors,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
    }


def main():
    global np, torch, torchaudio, tqdm, AutoProcessor, AutoModelForSpeechSeq2Seq

    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Whisper model/checkpoint path")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Package-relative hallucination manifest")
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR), help="Output directory")
    parser.add_argument("--tag", default="baseline", help="Output tag")
    parser.add_argument("--limit", type=int, default=None, help="Debug only: run first N rows")
    args = parser.parse_args()

    import numpy as np
    import torch
    import torchaudio
    from tqdm import tqdm
    from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    manifest_path = Path(args.manifest)
    output_dir = Path(args.output_dir) / args.tag
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_manifest(manifest_path)
    if args.limit is not None:
        rows = rows[: args.limit]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = args.model
    print(f"Device : {device}  GPU: {args.gpu}")
    print(f"Model  : {model_path}")
    print(f"Rows   : {len(rows)}")
    print(f"Output : {output_dir}")

    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_path, torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
    model.eval()

    vocab = processor.tokenizer.get_vocab()
    forced = [[1, vocab["<|zh|>"]], [2, vocab["<|transcribe|>"]]]

    detail_rows = []
    counts = {}

    def append_result(row, text, error):
        package_file = row["package_file"]
        gt_chars = int(float(row["gt_chars"])) if row.get("gt_chars") else 0
        gt_text = row.get("gt_text", "")
        output_chars = len(text.replace(" ", ""))
        ratio = output_chars / max(gt_chars, 1)
        is_hallucination = ratio > RATIO_THRESHOLD
        mer_stats = compute_mer(gt_text, text) if gt_text else {
            "mer": 0.0,
            "words": 0,
            "errors": 0,
            "substitutions": 0,
            "deletions": 0,
            "insertions": 0,
        }
        source = row["dataset_source"]
        bucket = counts.setdefault(source, {
            "total": 0,
            "hallucination": 0,
            "words": 0,
            "errors": 0,
            "substitutions": 0,
            "deletions": 0,
            "insertions": 0,
        })
        bucket["total"] += 1
        bucket["hallucination"] += int(is_hallucination)
        bucket["words"] += mer_stats["words"]
        bucket["errors"] += mer_stats["errors"]
        bucket["substitutions"] += mer_stats["substitutions"]
        bucket["deletions"] += mer_stats["deletions"]
        bucket["insertions"] += mer_stats["insertions"]

        detail_rows.append({
            **row,
            "model_tag": args.tag,
            "gt_text": gt_text,
            "output_text": text,
            "output_chars": output_chars,
            "output_ratio": f"{ratio:.2f}",
            "is_hallucination": is_hallucination,
            "mer": f"{mer_stats['mer']:.4f}",
            "mer_words": mer_stats["words"],
            "mer_errors": mer_stats["errors"],
            "mer_substitutions": mer_stats["substitutions"],
            "mer_deletions": mer_stats["deletions"],
            "mer_insertions": mer_stats["insertions"],
            "error": error,
        })

    dtype = torch.float16 if device == "cuda" else torch.float32
    for row in tqdm(rows, desc=args.tag):
        text = ""
        error = ""
        audio_path = PACKAGE_DIR / row["package_file"]
        try:
            audio = load_mono_16k(audio_path)
            inputs = processor(audio, sampling_rate=SR, return_tensors="pt")
            feats = inputs.input_features.to(device, dtype=dtype)
            with torch.no_grad():
                ids = model.generate(
                    feats,
                    forced_decoder_ids=forced,
                    num_beams=1,
                    do_sample=False,
                )
            text = processor.tokenizer.decode(
                ids[0].tolist(), skip_special_tokens=True
            ).strip()
        except Exception as exc:
            error = str(exc)

        append_result(row, text, error)

    total = len(detail_rows)
    hal_total = sum(1 for r in detail_rows if r["is_hallucination"])
    total_words = sum(c["words"] for c in counts.values())
    total_errors = sum(c["errors"] for c in counts.values())
    summary_rows = [{
        "model_tag": args.tag,
        "dataset_source": "all",
        "hallucination_count": hal_total,
        "total": total,
        "hallucination_rate": f"{(hal_total / total * 100) if total else 0:.2f}",
        "MER_all": f"{(total_errors / total_words) if total_words else 0:.4f}",
        "mer_words": total_words,
        "mer_errors": total_errors,
    }]
    for source, c in sorted(counts.items()):
        summary_rows.append({
            "model_tag": args.tag,
            "dataset_source": source,
            "hallucination_count": c["hallucination"],
            "total": c["total"],
            "hallucination_rate": f"{(c['hallucination'] / c['total'] * 100) if c['total'] else 0:.2f}",
            "MER_all": f"{(c['errors'] / c['words']) if c['words'] else 0:.4f}",
            "mer_words": c["words"],
            "mer_errors": c["errors"],
        })

    detail_path = output_dir / "hallucination_detail.csv"
    with detail_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detail_rows)

    summary_path = output_dir / "hallucination_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\nSummary")
    for row in summary_rows:
        print(
            f"{row['dataset_source']:<32} "
            f"{row['hallucination_count']:>5}/{row['total']:<5} "
            f"{row['hallucination_rate']:>7}%  "
            f"MER={row['MER_all']}"
        )
    print(f"\nDetail : {detail_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
