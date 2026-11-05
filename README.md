# 幻覺測試音檔交接說明

這份資料包提供兩個交接任務：

1. 測模型在已知幻覺條件上的 hallucination rate。
2. 測模型在一般 AUO 語音測試集上的 MER。


## 接手後先看這三個位置

| 位置 | 用途 |
|------|------|
| `hallucination_testset/` | 已知幻覺測試音檔，主要用來測 hallucination rate |
| `general_testsets/` | 一般語音辨識測試集，主要用來測 MER |
| `scripts/` | 推論、幻覺率統計、MER 計算腳本 |

如果只想快速開始，直接照下面兩段指令跑。

執行前請先準備可使用 `torch`、`torchaudio`、`transformers`、`jiwer`、`opencc`
的 conda 環境

## 任務一：測幻覺率

在 `audio_package/` 目錄下執行：

```bash
python -u scripts/run_hallucination_test.py \
  --gpu 0 \
  --tag baseline
```

這個指令會：

- 讀取 `manifests/hallucination_testset_manifest.csv`
- 對 `hallucination_testset/` 內全部 2,206 筆音檔跑推論
- 用 `output_chars / gt_chars > 2.0` 判斷是否仍為幻覺
- 用 `gt_text` 同時計算 MER
- 輸出每筆結果、整體 hallucination rate 與 MER_all

注意：這批幻覺條件原本是用 baseline Whisper 逐筆推論篩出來的，manifest 裡的
`baseline_ratio` 全部都大於 2.0。正式重跑時也要用逐筆 `generate()`，此交接包的
`run_hallucination_test.py` 已固定逐筆推論。

輸出位置：

```text
hallucination_results/baseline/
  hallucination_detail.csv
  hallucination_summary.csv
```

本交接包另保留一份 baseline 參考結果：

```text
hallucination_results/baseline_manifest_reference/
  hallucination_detail.csv
  hallucination_summary.csv
```

這份不是重新推論產生，而是直接根據
`manifests/hallucination_testset_manifest.csv` 內原始 baseline 欄位計算：
`baseline_ratio = baseline_output_chars / gt_chars`。這是產生本測試集時的正式篩選依據，
結果為 2,206/2,206 筆皆為 hallucination。

重點看：

```text
hallucination_summary.csv
```

其中：

- `dataset_source=all` 是整體幻覺率
- `dataset_source=v2_n300_overlay_reverb` 是 v2 子集合
- `dataset_source=new_noise_musan_urbansound8k` 是 new_noise 子集合
- `MER_all` 是這批幻覺測試音檔上的辨識錯誤率

`hallucination_detail.csv` 會包含每筆：

- `gt_text`
- `output_text`
- `is_hallucination`
- `mer`
- `mer_substitutions`
- `mer_deletions`
- `mer_insertions`

## 任務二：測一般語音 MER

先跑一般測試集推論：

```bash
python -u scripts/run_inference_testsets.py \
  --gpu 0 \
  --q1
```

若只想先確認其中一個測試集，例如 `test1`：

```bash
python -u scripts/run_inference_testsets.py \
  --gpu 0 \
  --tag_prefix check_test1_ \
  --sets test1

python scripts/calculate_mer.py \
  --tag check_test1_baseline \
  --sets test1
```

再計算 MER：

```bash
python scripts/calculate_mer.py \
  --tag baseline \
  --sets test1 test2 test3 test4 1hour
```

推論輸出：

```text
inference_results/baseline/
  test1_raw.txt
  test2_raw.txt
  test3_raw.txt
  test4_raw.txt
  1hour_raw.txt
```

MER 輸出：

```text
mer_results/baseline_mer/
  summary.txt
  test1_mer.txt
  test2_mer.txt
  test3_mer.txt
  test4_mer.txt
  1hour_mer.txt
```

重點看：

```text
mer_results/baseline_mer/summary.txt
```

## 幻覺測試集說明

主要資料夾：

```text
hallucination_testset/
  v2_n300_overlay_reverb/
  new_noise_musan_urbansound8k/
```

數量：

| 子集合 | 筆數 | 用途 |
|--------|------|------|
| `v2_n300_overlay_reverb` | 1,749 | 用各種固定類型噪音+條件模擬的幻覺 |
| `new_noise_musan_urbansound8k` | 457 | MUSAN noise + UrbanSound8K 真實噪音疊加產生的幻覺 |
| total | 2,206 | 整體幻覺測試集 |

幻覺測試統一使用：

```text
manifests/hallucination_testset_manifest.csv
```

這份 manifest 的 `package_file` 欄位是本包內音檔位置。`run_hallucination_test.py` 會直接讀這份表，不需要手動指定每個子資料夾。

常用欄位：

| 欄位 | 說明 |
|------|------|
| `dataset_source` | 幻覺資料來源子集合 |
| `package_file` | 本包內音檔相對路徑 |
| `stem` | clean speech stem |
| `noise_type` | 噪音類型 |
| `snr_db` | SNR 條件 |
| `noise_dur` | silence/noise duration |
| `position` | 噪音位置 |
| `baseline_output_chars` | baseline Whisper-small 輸出字數 |
| `gt_chars` | ground truth 字數 |
| `gt_text` | ground truth 文字 |
| `baseline_ratio` | baseline 輸出字數比例 |

## 一般 MER 測試集內容

```text
general_testsets/
  test1/
  test2/
  test3/
  test4/
  q1_1hour/
  refs/
```

數量：

| 測試集 | 筆數 |
|--------|------|
| `test1` | 252 |
| `test2` | 252 |
| `test3` | 252 |
| `test4` | 252 |
| `q1_1hour` | 419 |

`test1`、`test2` 是一般乾淨語音測試集；`test3` 是 `test1` 的加噪版本，
`test4` 是 `test2` 的加噪版本。因為加噪後語音內容不變，所以 MER 計算時：
`test3` 沿用 `test1_ref.txt`，`test4` 沿用 `test2_ref.txt`。

reference 檔案：

```text
general_testsets/refs/
  test1_ref.txt
  test2_ref.txt
  test_1hour_ref.txt
```

MER 對應：

- `test1` 使用 `test1_ref.txt`
- `test2` 使用 `test2_ref.txt`
- `test3` 使用 `test1_ref.txt`
- `test4` 使用 `test2_ref.txt`
- `1hour` 使用 `test_1hour_ref.txt`

## clean_speech_300 是什麼

```text
clean_speech_300/
  clean_speech_list_300.txt
  audio_by_speaker/
```

這 300 筆不是測試結果，而是產生幻覺合成音檔時使用的 clean speech pool。它們來自 Q1/1hour，依 baseline MER 排序挑選，作為疊加噪音前的乾淨語音來源。

接手者通常不需要直接跑這批資料；除非要重新生成 overlay/noise 測試資料，才需要使用它。

## 檔名與路徑規則

- 所有 `.wav` 都保留原始檔名。
- 本資料包內的 manifest 都使用 package-relative 路徑。
- 接手者不需要原始實驗資料夾的絕對路徑。
- 要定位音檔時，請使用 manifest 的 `package_file` 欄位。

## scripts 說明

```text
scripts/
  run_hallucination_test.py
  run_inference_testsets.py
  calculate_mer.py
  README.md
```

| 腳本 | 用途 |
|------|------|
| `run_hallucination_test.py` | 對整合幻覺測試集跑推論並計算 hallucination rate |
| `run_inference_testsets.py` | 對一般測試集 test1~4/Q1 跑推論 |
| `calculate_mer.py` | 根據推論 raw txt 與 refs 計算 MER |

更多參數請看：

```bash
python scripts/run_hallucination_test.py --help
python scripts/run_inference_testsets.py --help
python scripts/calculate_mer.py --help
```

`run_hallucination_test.py` 會逐筆執行 Whisper `generate()`，以符合原始
hallucinated conditions 的產生流程。


整包大小約 4.0G。
