# 交接包腳本說明

這個資料夾提供兩類測試腳本：

1. 幻覺測試：對 `hallucination_testset/` 跑推論，計算 hallucination rate 與 MER。
2. 一般語音辨識測試：對 `general_testsets/` 跑推論，再計算 MER。

執行時請先切到 `audio_package/` 根目錄：

```bash
cd /path/to/audio_package
```

請先準備可使用 `torch`、`torchaudio`、`transformers`、`jiwer`、`opencc` 的
Python 環境；不限定使用哪一種環境管理工具。

## 1. 幻覺測試

直接對整合後的幻覺測試集跑推論：

```bash
python -u scripts/run_hallucination_test.py \
  --gpu 0 \
  --tag baseline
```

預設讀取：

```text
manifests/hallucination_testset_manifest.csv
hallucination_testset/
```

判斷規則：

```text
output_chars / gt_chars > 2.0
```

同時會使用 manifest 內的 `gt_text` 計算 MER。

輸出：

```text
hallucination_results/baseline/
  hallucination_detail.csv
  hallucination_summary.csv
```

`hallucination_summary.csv` 會包含：

- `hallucination_rate`
- `MER_all`

`hallucination_detail.csv` 會包含：

- `gt_text`
- `output_text`
- `is_hallucination`
- `mer`

如果要測 head06 ep05 checkpoint：

```bash
python -u scripts/run_hallucination_test.py \
  --gpu 0 \
  --model ../../checkpoints/whisper-small-head06-10ep/checkpoint-epoch05 \
  --tag head06_ep05
```

## 2. 一般測試集推論

對 `general_testsets/test1~4` 跑推論；加 `--q1` 時同時跑 Q1/1hour：

```bash
python -u scripts/run_inference_testsets.py \
  --gpu 0 \
  --q1
```

只想先測單一測試集時可用 `--sets`：

```bash
python -u scripts/run_inference_testsets.py \
  --gpu 0 \
  --tag_prefix check_test1_ \
  --sets test1
```

預設讀取：

```text
general_testsets/test1/
general_testsets/test2/
general_testsets/test3/
general_testsets/test4/
general_testsets/q1_1hour/   # 加 --q1 時
```

預設輸出：

```text
inference_results/baseline/
  test1_raw.txt
  test2_raw.txt
  test3_raw.txt
  test4_raw.txt
  1hour_raw.txt
```

如果要測 head06 ep05 checkpoint：

```bash
python -u scripts/run_inference_testsets.py \
  --gpu 0 \
  --model ../../checkpoints/whisper-small-head06-10ep/checkpoint-epoch05 \
  --tag_prefix head06_ep05_ \
  --q1
```

輸出會在：

```text
inference_results/head06_ep05_baseline/
```

## 3. MER 計算

一般測試集推論完成後，執行：

```bash
python scripts/calculate_mer.py \
  --tag baseline \
  --sets test1 test2 test3 test4 1hour
```

若要計算 head06 ep05：

```bash
python scripts/calculate_mer.py \
  --tag head06_ep05_baseline \
  --sets test1 test2 test3 test4 1hour
```

MER 會讀：

```text
inference_results/<tag>/*_raw.txt
general_testsets/refs/*.txt
```

並輸出：

```text
mer_results/<tag>_mer/
  test*_norm.txt
  test*_mer.txt
  test*_errors.txt
  test*_ignored.txt
  summary.txt
```

## 補充

- `test1`、`test2` 是一般乾淨語音測試集。
- `test3` 是 `test1` 的加噪版本，語音內容相同，只是加入噪音。
- `test4` 是 `test2` 的加噪版本，語音內容相同，只是加入噪音。
- `test3` 使用 `test1_ref.txt`。
- `test4` 使用 `test2_ref.txt`。
- `1hour` 使用 `test_1hour_ref.txt`。
- `run_inference_testsets.py` 預設只跑 baseline；需要 head mask 時使用 `--heads 6`，需要全部 head 時使用 `--all_heads`。
- `run_hallucination_test.py` 會逐筆執行 Whisper `generate()`，以符合原始 hallucinated conditions 的產生流程。
