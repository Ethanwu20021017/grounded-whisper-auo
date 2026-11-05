"""
calculate_mer.py
對 audio_package/inference_results/<tag>/ 下的 raw.txt 執行：
  1. 正規化（同 mer/1normalize.py 邏輯）
  2. 計算 MER（同 mer/3error.py 邏輯）

ref 檔案中 common_voice_zh-TW_*.wav 的 ID 存為 voice_zh-TW_*，
因此正規化後的 hyp 會自動 strip "common_" 前綴以利配對。

輸出（audio_package/mer_results/<tag>_mer/）：
  test1_norm.txt    ← 正規化後的 hyp
  test1_mer.txt     ← 逐筆詳細報告
  test1_errors.txt  ← 錯誤對統計
  test1_ignored.txt ← MER > 0.9 音檔清單
  summary.txt       ← 各測試集 MER 總覽

Usage:
  cd /path/to/audio_package
  python scripts/calculate_mer.py --tag baseline --sets test1 test2 test3 test4 1hour
  python scripts/calculate_mer.py --tag head06_ep05_baseline --sets test1 test2 test3 test4 1hour
"""

import os
import re
import argparse
from pathlib import Path
import jiwer
from difflib import SequenceMatcher
from collections import Counter
from opencc import OpenCC

PACKAGE_DIR = Path(__file__).resolve().parents[1]
MER_DIR = PACKAGE_DIR / "general_testsets" / "refs"
DEFAULT_INPUT_DIR = PACKAGE_DIR / "inference_results"
DEFAULT_OUTPUT_DIR = PACKAGE_DIR / "mer_results"
# test set → ref file
REF_MAP = {
    "test1": "test1_ref.txt",
    "test2": "test2_ref.txt",
    "test3": "test1_ref.txt",   # noisy version of test1
    "test4": "test2_ref.txt",   # noisy version of test2
    "1hour": "test_1hour_ref.txt",
}

ALL_SETS = list(REF_MAP.keys())

# RAW_DIR / OUT_DIR are set in main() based on --tag

# ──────────────────────────────────────────────
# Normalization (from mer/1normalize.py)
# ──────────────────────────────────────────────
_cc = OpenCC("s2t")

def _segment_alphanum(word):
    for prefix, length in [("OK", 2), ("Over", 4), ("over", 4), ("CRUB", 4)]:
        if word.startswith(prefix) and len(word) > length:
            return prefix + " " + _segment_alphanum(word[length:])
    if re.search(r"\d", word) and re.search(r"[A-Za-z]", word):
        groups = re.findall(r"[A-Za-z]+|\d+", word)
        if len(groups) > 2 and groups[0].isalpha() and groups[1].isdigit():
            groups[0] = groups[0] + groups[1]
            groups = [groups[0]] + groups[2:]
        new_groups = []
        for grp in groups:
            if grp.isalpha():
                s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1 \2", grp)
                grp = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s1)
                new_groups.extend(grp.split())
            else:
                new_groups.append(grp)
        return " ".join(new_groups)
    elif word.isalpha():
        if word.isupper():
            return word
        s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1 \2", word)
        return re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s1)
    return word

def normalize_text(text):
    text = _cc.convert(text)
    text = re.sub(r"(?<=[\u4e00-\u9fff])(?=[\u4e00-\u9fff])", " ", text)
    text = re.sub(r"([\u4e00-\u9fff])([a-zA-Z0-9])", r"\1 \2", text)
    text = re.sub(r"([a-zA-Z0-9])([\u4e00-\u9fff])", r"\1 \2", text)
    text = re.sub(r"[()、,/:，。：]", " ", text)
    text = re.sub(r"([^\w\s])", r" \1 ", text)
    text = re.sub(r"([A-Za-z])(\d)", r"\1 \2", text)
    text = re.sub(r"(\d)([A-Za-z])", r"\1 \2", text)
    text = re.sub(r"\b[A-Za-z0-9]+\b",
                  lambda m: _segment_alphanum(m.group(0)), text)
    return re.sub(r"\s+", " ", text).strip()

# ──────────────────────────────────────────────
# MER computation (from mer/3error.py)
# ──────────────────────────────────────────────
synonym_groups = [
    {"零", "0"}, {"一", "1"}, {"二", "2"}, {"三", "3"}, {"四", "4"},
    {"五", "5"}, {"六", "6"}, {"七", "7"}, {"八", "8"}, {"九", "9"},
    {"十", "10"}, {"#", "井", "井號"}, {"汙", "污"}, {"*", "x"},
    {" ", "-"}, {"&", "和"},
]
synonym_map = {}
for grp in synonym_groups:
    std = sorted(grp)[0]
    for w in grp:
        synonym_map[w] = std

def _syn_normalize(text):
    return " ".join(synonym_map.get(w, w) for w in text.split())

def _highlight(ref, hyp):
    ref_words, hyp_words = ref.split(), hyp.split()
    matcher = SequenceMatcher(None, ref_words, hyp_words)
    h_ref, h_hyp, pairs = [], [], []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            h_ref.extend(ref_words[i1:i2])
            h_hyp.extend(hyp_words[j1:j2])
        elif tag == "replace":
            for k in range(max(i2 - i1, j2 - j1)):
                rw = ref_words[i1 + k] if i1 + k < i2 else "∅"
                hw = hyp_words[j1 + k] if j1 + k < j2 else "∅"
                h_ref.append(f"✏️ {rw} → {hw}")
                h_hyp.append(f"✏️ {hw}")
                pairs.append(f"{rw} → {hw}")
        elif tag == "delete":
            for rw in ref_words[i1:i2]:
                h_ref.append(f"~~{rw}~~")
            h_hyp.extend(["∅"] * (i2 - i1))
        elif tag == "insert":
            h_ref.extend(["∅"] * (j2 - j1))
            for hw in hyp_words[j1:j2]:
                h_hyp.append(f"➕ [{hw}]")
    return " ".join(h_ref), " ".join(h_hyp), pairs


def _jiwer_measures(ref, hyp):
    """Return a common dict for both jiwer <= 3.x and jiwer >= 4.x."""
    if hasattr(jiwer, "compute_measures"):
        return jiwer.compute_measures(ref, hyp)
    result = jiwer.process_words(ref, hyp)
    return {
        "wer": result.wer,
        "substitutions": result.substitutions,
        "deletions": result.deletions,
        "insertions": result.insertions,
    }

def load_data(path, strip_common=False):
    data = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            key = parts[0]
            if strip_common and key.startswith("common_"):
                key = key[len("common_"):]
            data[key] = parts[1].lower() if len(parts) > 1 else ""
    return data

def compute_mer(ref_data, hyp_data, out_prefix):
    mer_txt      = out_prefix + "_mer.txt"
    errors_txt   = out_prefix + "_errors.txt"
    ignored_txt  = out_prefix + "_ignored.txt"

    common = sorted(set(ref_data) & set(hyp_data))
    missing_hyp = set(ref_data) - set(hyp_data)
    missing_ref = set(hyp_data) - set(ref_data)
    if missing_hyp:
        print(f"  ⚠️ ref 有但 hyp 缺少 {len(missing_hyp)} 筆: {', '.join(sorted(missing_hyp)[:5])}…")
    if missing_ref:
        print(f"  ⚠️ hyp 有但 ref 缺少 {len(missing_ref)} 筆")

    total_err_all = total_wds_all = 0
    total_err_flt = total_wds_flt = 0
    total_del = total_ins = total_sub = 0
    err_counter = Counter()
    ignored = []

    with open(mer_txt, "w", encoding="utf-8") as fo:
        fo.write("🔹 每則 MER 詳細數據（含錯誤標記）：\n\n")
        for uid in common:
            orig_ref = ref_data[uid]
            orig_hyp = hyp_data[uid]
            r = _syn_normalize(orig_ref)
            h = _syn_normalize(orig_hyp)
            m = _jiwer_measures(r, h)
            mer = m["wer"]
            sub, dlt, ins = m["substitutions"], m["deletions"], m["insertions"]
            wc = len(r.split())
            hr, hh, pairs = _highlight(r, h)

            total_err_all += sub + dlt + ins
            total_wds_all += wc

            if mer <= 0.9:
                total_err_flt += sub + dlt + ins
                total_wds_flt += wc
                total_del += dlt
                total_ins += ins
                total_sub += sub
                err_counter.update(pairs)
            else:
                ignored.append((uid, orig_ref, orig_hyp, mer, dlt, sub, ins, wc, hr, hh))

            fo.write(f"🔸 ID: {uid}\n")
            fo.write(f"    參考: {orig_ref}\n")
            fo.write(f"    轉錄: {orig_hyp}\n")
            fo.write(f"    🔹 MER: {mer:.4f}\n")
            fo.write(f"    ➖ 刪除 (D): {dlt}\n")
            fo.write(f"    ✏️ 取代 (S): {sub}\n")
            fo.write(f"    ➕ 插入 (I): {ins}\n")
            fo.write(f"    📌 總詞數: {wc}\n")
            fo.write(f"    🔍 錯誤標記:\n")
            fo.write(f"        參考: {hr}\n")
            fo.write(f"        轉錄: {hh}\n\n")

        mer_all = total_err_all / total_wds_all if total_wds_all else 0
        mer_flt = total_err_flt / total_wds_flt if total_wds_flt else 0
        fo.write(f"   📌 MER（全部）：{mer_all:.4f}\n")
        fo.write(f"   📌 過濾高 MER 後 MER：{mer_flt:.4f}\n")
        if total_wds_flt:
            fo.write(f"   ➖ 平均刪除: {total_del / total_wds_flt:.4f}\n")
            fo.write(f"   ✏️ 平均取代: {total_sub / total_wds_flt:.4f}\n")
            fo.write(f"   ➕ 平均插入: {total_ins / total_wds_flt:.4f}\n")
        fo.write(f"   📌 過濾後有效單詞總數: {total_wds_flt}\n")
        fo.write(f"   🚫 高 MER 音檔數量 (MER > 0.9): {len(ignored)}\n")

    with open(errors_txt, "w", encoding="utf-8") as ef:
        for pair, cnt in err_counter.most_common():
            ef.write(f"{pair}\t{cnt}\n")

    with open(ignored_txt, "w", encoding="utf-8") as igf:
        igf.write("🚫 被標記為高 MER（MER > 0.9）的音檔詳細資訊：\n\n")
        for uid, orig_ref, orig_hyp, mer, dlt, sub, ins, wc, hr, hh in ignored:
            igf.write(f"🔸 ID: {uid}\n")
            igf.write(f"    參考: {orig_ref}\n")
            igf.write(f"    轉錄: {orig_hyp}\n")
            igf.write(f"    🔹 MER: {mer:.4f}\n")
            igf.write(f"    ➖ 刪除 (D): {dlt}\n")
            igf.write(f"    ✏️ 取代 (S): {sub}\n")
            igf.write(f"    ➕ 插入 (I): {ins}\n")
            igf.write(f"    📌 總詞數: {wc}\n")
            igf.write(f"        參考: {hr}\n")
            igf.write(f"        轉錄: {hh}\n\n")

    return {
        "common": len(common),
        "mer_all": mer_all,
        "mer_filtered": mer_flt,
        "high_mer_count": len(ignored),
        "del_rate": total_del / total_wds_flt if total_wds_flt else 0,
        "sub_rate": total_sub / total_wds_flt if total_wds_flt else 0,
        "ins_rate": total_ins / total_wds_flt if total_wds_flt else 0,
    }


def run_set(set_name, raw_dir, out_dir):
    raw_path = raw_dir / f"{set_name}_raw.txt"
    ref_path = MER_DIR / REF_MAP[set_name]
    norm_path = out_dir / f"{set_name}_norm.txt"
    out_prefix = str(out_dir / set_name)

    if not raw_path.exists():
        print(f"  ✗ 找不到 {raw_path}")
        return None
    if not ref_path.exists():
        print(f"  ✗ 找不到 reference {ref_path}")
        return None

    # Step 1: Normalize
    print(f"  正規化 {set_name}_raw.txt …", end=" ", flush=True)
    norm_lines = []
    with raw_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(" ", 1)
            fname = parts[0]
            text = parts[1] if len(parts) > 1 else ""
            norm_lines.append(f"{fname} {normalize_text(text)}")
    with norm_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(norm_lines))
    print(f"→ {norm_path}")

    # Step 2: Load ref + hyp, strip common_ prefix from hyp IDs
    ref_data = load_data(ref_path, strip_common=False)
    hyp_data = load_data(norm_path, strip_common=True)

    # Step 3: Compute MER
    stats = compute_mer(ref_data, hyp_data, out_prefix)
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sets", nargs="+", default=ALL_SETS, choices=ALL_SETS)
    parser.add_argument("--tag", default="baseline",
                        help="對應 inference_results/<tag>/ 的推論輸出目錄（預設: baseline）")
    parser.add_argument("--input_dir", default=str(DEFAULT_INPUT_DIR),
                        help="推論結果根目錄，預設為 audio_package/inference_results")
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR),
                        help="MER 輸出根目錄，預設為 audio_package/mer_results")
    args = parser.parse_args()

    raw_dir = Path(args.input_dir) / args.tag
    out_dir = Path(args.output_dir) / f"{args.tag}_mer"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Raw 來源：{raw_dir}")
    print(f"MER 輸出：{out_dir}")

    summary_rows = []
    for set_name in args.sets:
        print(f"\n[{set_name}]")
        stats = run_set(set_name, raw_dir, out_dir)
        if stats:
            print(f"  配對筆數：{stats['common']}")
            print(f"  MER（全部）：{stats['mer_all']:.4f}")
            print(f"  MER（過濾後）：{stats['mer_filtered']:.4f}")
            print(f"  高 MER 筆數：{stats['high_mer_count']}")
            summary_rows.append((set_name, stats))

    # Summary table
    summary_path = out_dir / "summary.txt"
    with summary_path.open("w", encoding="utf-8") as f:
        f.write(f"{args.tag} MER Summary\n")
        f.write("=" * 70 + "\n")
        f.write(f"{'Set':<8} {'#':<6} {'MER':>7} {'MER_flt':>8} {'Del':>7} {'Sub':>7} {'Ins':>7} {'HighMER':>8}\n")
        f.write("-" * 70 + "\n")
        for set_name, s in summary_rows:
            f.write(
                f"{set_name:<8} {s['common']:<6} {s['mer_all']:>7.4f} "
                f"{s['mer_filtered']:>8.4f} {s['del_rate']:>7.4f} "
                f"{s['sub_rate']:>7.4f} {s['ins_rate']:>7.4f} "
                f"{s['high_mer_count']:>8}\n"
            )

    print(f"\n全部完成。結果目錄：{out_dir}")
    print(f"總覽：{summary_path}")

    # Print summary table to stdout
    print()
    with summary_path.open() as f:
        print(f.read())


if __name__ == "__main__":
    main()
