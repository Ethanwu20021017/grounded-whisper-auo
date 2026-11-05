"""
run_inference_testsets.py
對 audio_package/general_testsets/ 內的 test1/test2/test3/test4 跑 Whisper 推論。
加 --q1 時會同時跑 general_testsets/q1_1hour/。
預設只跑 baseline；需要 head mask 時再指定 --heads 或 --all_heads。
MER 計算請接著跑 calculate_mer.py --tag <輸出tag>。

Usage:
  cd /path/to/audio_package
  python -u scripts/run_inference_testsets.py --gpu 0 --q1
  python -u scripts/run_inference_testsets.py \
      --gpu 0 --model ../../checkpoints/whisper-small-head06-10ep/checkpoint-epoch05 \
      --tag_prefix head06_ep05_ --q1
"""

import argparse
from pathlib import Path
import os

PACKAGE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = "openai/whisper-small"
DATA_DIR = PACKAGE_DIR / "general_testsets"
RESULTS = PACKAGE_DIR / "inference_results"
SR         = 16000

TEST_SETS  = ["test1", "test2", "test3", "test4"]
Q1_DIR     = DATA_DIR / "q1_1hour"


def load_mono_16k(path):
    wav, sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav.squeeze().numpy().astype(np.float32)


def apply_head_mask(model, head_ids):
    if not head_ids:
        return
    head_dim = model.config.d_model // model.config.decoder_attention_heads
    with torch.no_grad():
        for layer in model.model.decoder.layers:
            for hid in head_ids:
                s, e = hid * head_dim, (hid + 1) * head_dim
                layer.self_attn.out_proj.weight[:, s:e] = 0


def collect_audio(test_set):
    d = DATA_DIR / test_set
    return sorted(d.glob("*.wav"))


def transcribe(model, processor, audio_files, test_set, forced_ids, device):
    results = []
    for path in tqdm(audio_files, desc=test_set, leave=False):
        try:
            audio  = load_mono_16k(path)
            inputs = processor(audio, sampling_rate=SR, return_tensors="pt")
            feats  = inputs.input_features.to(device, dtype=torch.float16)
            with torch.no_grad():
                ids = model.generate(
                    feats,
                    forced_decoder_ids=forced_ids,
                    num_beams=1,
                    do_sample=False,
                )
            text = processor.tokenizer.decode(ids[0].tolist(), skip_special_tokens=True).strip()
        except Exception as e:
            text = f"[ERROR:{e}]"
        results.append((path.name, text))
    return results


def main():
    global DATA_DIR, Q1_DIR, np, torch, torchaudio, tqdm, AutoProcessor, AutoModelForSpeechSeq2Seq
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--model", type=str, default=None,
                        help=f"自訂模型路徑（預設: {MODEL_PATH}）")
    parser.add_argument("--data_dir", type=str, default=str(DATA_DIR),
                        help="測試集根目錄，預設為 audio_package/general_testsets")
    parser.add_argument("--output_dir", type=str, default=str(RESULTS),
                        help="推論輸出根目錄，預設為 audio_package/inference_results")
    parser.add_argument("--tag_prefix", type=str, default="",
                        help="輸出 tag 前綴，例如 head06_ep05_ 讓結果存到 inference_results/head06_ep05_baseline/")
    parser.add_argument("--heads", nargs="*", type=int, default=None,
                        help="額外跑指定 head mask，例如 --heads 6；預設只跑 baseline")
    parser.add_argument("--all_heads", action="store_true",
                        help="跑 baseline + head_00 到 head_11")
    parser.add_argument("--combos", nargs="*", type=str, default=None,
                        help="額外跑組合 heads，格式 5,6 5,9 6,9 5,6,9")
    parser.add_argument("--sets", nargs="*", default=TEST_SETS, choices=TEST_SETS,
                        help="要跑的一般測試集，預設 test1 test2 test3 test4")
    parser.add_argument("--q1", action="store_true",
                        help="同時跑 Q1（general_testsets/q1_1hour）")
    args = parser.parse_args()

    import numpy as np
    import torch
    import torchaudio
    from tqdm import tqdm
    from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    model_path = args.model if args.model else MODEL_PATH
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    DATA_DIR = data_dir
    Q1_DIR = data_dir / "q1_1hour"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device：{device}  GPU：{args.gpu}")
    print(f"Model：{model_path}")
    print(f"Data ：{data_dir}")
    print(f"Out  ：{output_dir}\n")

    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_path, torch_dtype=torch.float16
    ).to(device)
    model.eval()

    n_heads = model.config.decoder_attention_heads
    vocab   = processor.tokenizer.get_vocab()
    forced  = [[1, vocab["<|zh|>"]], [2, vocab["<|transcribe|>"]]]

    clean_state = {k: v.clone() for k, v in model.state_dict().items()}

    pfx = args.tag_prefix
    configs = [([], f"{pfx}baseline")]
    if args.all_heads:
        configs.extend(([h], f"{pfx}head_{h:02d}") for h in range(n_heads))
    elif args.heads is not None:
        configs.extend(([h], f"{pfx}head_{h:02d}") for h in args.heads)

    # 組合 heads
    if args.combos:
        for combo_str in args.combos:
            ids  = [int(x) for x in combo_str.split(",")]
            tag_ = "combo_" + "_".join(f"{i:02d}" for i in sorted(ids))
            configs.append((ids, tag_))

    # 預先收集各 test set 的音檔清單
    selected_sets = args.sets
    audio_files = {ts: collect_audio(ts) for ts in selected_sets}
    for ts, files in audio_files.items():
        print(f"  {ts}: {len(files)} 筆")

    # Q1
    if args.q1:
        q1_files = sorted(Q1_DIR.glob("*/*.wav"))
        print(f"  Q1  : {len(q1_files)} 筆")
    print()

    for head_ids, tag in configs:
        model.load_state_dict(clean_state)
        apply_head_mask(model, head_ids)
        model.eval()

        out_dir = output_dir / tag
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"[{tag}]")
        for ts in selected_sets:
            out_path = out_dir / f"{ts}_raw.txt"
            results  = transcribe(model, processor, audio_files[ts], ts, forced, device)
            with open(out_path, "w", encoding="utf-8") as f:
                for fname, text in results:
                    f.write(f"{fname} {text}\n")

        if args.q1:
            out_path = out_dir / "1hour_raw.txt"
            q1_results = []
            for path in tqdm(q1_files, desc="Q1", leave=False):
                fname = path.name
                try:
                    audio  = load_mono_16k(path)
                    inputs = processor(audio, sampling_rate=SR, return_tensors="pt")
                    feats  = inputs.input_features.to(device, dtype=torch.float16)
                    with torch.no_grad():
                        ids = model.generate(feats, forced_decoder_ids=forced,
                                             num_beams=1, do_sample=False)
                    text = processor.tokenizer.decode(ids[0].tolist(), skip_special_tokens=True).strip()
                except Exception as e:
                    text = f"[ERROR:{e}]"
                q1_results.append((fname, text))
            with open(out_path, "w", encoding="utf-8") as f:
                for fname, text in q1_results:
                    f.write(f"{fname} {text}\n")

        sets_done = selected_sets + (["Q1"] if args.q1 else [])
        print(f"  → {out_dir}/")


if __name__ == "__main__":
    main()
