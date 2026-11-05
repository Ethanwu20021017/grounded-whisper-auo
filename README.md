# Grounded-Whisper：工廠語音辨識幻覺分析與抑制

本專案研究 Whisper-small 在工廠語音及加噪條件下產生的長輸出幻覺，內容包含推論程式、三指標分析、幻覺抑制方法、評估流程與實驗結果。

研究分為兩個方向：

- **方法一：Three-metric Evidence Stop**  
  使用音訊涵蓋長度、Token 分布信心與 Token–音訊對齊信心，判斷模型是否已缺乏新的音訊證據；再搭配 Token 重複循環偵測，移除後續不受音訊支持的重複輸出。

- **方法二：Attention Head Suppression**  
  觀察遮蔽 Whisper decoder self-attention head 後，幻覺率與辨識品質的變化，並評估指定 Attention Head 微調的效果。

目前方法一的主要程式、校準資料與正式結果皆包含於本專案。方法二則提供一般測試集的 Attention Head 遮罩程式及 checkpoint 評估入口。

---

## 1. 主要結果

### 1.1 Window Size 消融實驗

方法一分別以 4、8、16、32 個 Token 作為滑動窗口，其他主要觸發條件維持一致。

| Window Size | Hall2206 剩餘長輸出／2,206 | Test3 剩餘長輸出／252 | Test3 平均逐筆 MER | Test1–4 正常樣本輸出改動 |
|---:|---:|---:|---:|---:|
| Baseline | 2,061 | 12 | 0.8291 | — |
| 4 | 1,287 | 6 | 0.7410 | 0 / 995 |
| 8 | 545 | 4 | 0.6197 | 1 / 995 |
| 16 | 262 | 0 | 0.5227 | 1 / 995 |
| 32 | 209 | 1 | 0.5403 | 0 / 995 |

在 Hall2206 測試集中，W=32 將長輸出樣本由 2,061 筆降至 209 筆，相對減少 89.86%；Test3 平均逐筆 MER 則由 0.8291 降至 0.5403。

W=16 在 Test3 得到最低的平均逐筆 MER 0.5227，並將 Test3 的長輸出樣本由 12 筆降至 0 筆。

不同 Window Size 呈現不同取捨：

- **W=8**：原始正式實驗設定。
- **W=16**：目前在 Test3 得到最低 MER。
- **W=32**：目前在 Hall2206 得到最強的長輸出抑制效果，且未改動 Test1–4 中的 baseline 正常樣本。

Window Size 的比較結果來自目前的測試資料。若應用至不同場域或新的語音資料，仍需重新確認合適的窗口大小。

結果摘要位於：

```text
three_metric_stop_results/window_ablation_summary/window_key_comparison.csv
three_metric_stop_results/window_ablation_summary/window_dataset_summary.csv
```

### 1.2 長輸出幻覺定義

本研究以：

```text
output_chars / gt_chars > 2.0
```

作為「長輸出幻覺」的操作性定義。

這項指標主要辨識輸出長度明顯超出 Reference 的情況，例如模型持續輸出相同文字或重複句型。它無法涵蓋所有語意錯誤、短句幻覺或一般辨識錯誤，因此不等同於完整的語意幻覺評估。

表格中的「正常樣本」是指 baseline 沒有超過上述長度比例門檻的樣本，不代表該輸出已經由人工確認為完全正確。

Test1–4 共 1,008 筆，其中 baseline 長輸出樣本為 13 筆，其餘 995 筆用於統計正常輸出改動率。

Hall2206 是由先前 baseline 幻覺條件篩選形成的測試集合。原始 manifest 中的 2,206 筆都符合當時的長輸出條件；使用目前固定模型版本重新逐筆生成後，baseline 長輸出為 2,061 / 2,206。抑制前後的比較皆以同次重新生成的 baseline 為準。

---

## 2. 專案內容

本交付版本以實驗程式、參數、資料清單格式及結果摘要為主。

```text
grounded-whisper-auo/
├── README.md
├── PACKAGE_SUMMARY.txt
├── scripts/                    推論、分析、抑制與 MER 計算程式
├── manifests/                  資料清單、選樣及分片設定
├── results/                    經整理的正式結果摘要
└── docs/                       方法說明與實驗報告
```

完整內部實驗環境另包含下列資料與中間結果：

```text
audio_package/
├── scripts/
├── manifests/
├── general_testsets/
├── hallucination_testset/
├── clean_speech_300/
├── three_metric_stop_results/
├── three_metric_results/
├── token_grounding_results/
├── evidence_stop_results/
├── cag_results/
├── suppression_results/
├── hallucination_results/
├── inference_results/
├── mer_results/
├── experiment_logs/
└── teacher_report_20260826/
```

現有程式多數以專案根目錄作為相對路徑基準，因此執行前請先進入專案根目錄：

```bash
cd /path/to/audio_package
```

若只移動 `scripts/` 而沒有同步準備相依的 manifest、校準資料與測試音訊，部分程式將無法直接執行。

---

## 3. 環境與安裝

### 3.1 原始實驗環境

| 項目 | 版本 |
|---|---:|
| Python | 3.9.25 |
| PyTorch | 2.5.1 |
| torchaudio | 2.5.1 |
| PyTorch CUDA runtime | 11.8 |
| transformers | 4.44.2 |
| tokenizers | 0.19.1 |
| huggingface-hub | 0.34.4 |
| safetensors | 0.5.3 |
| NumPy | 2.0.1 |
| jiwer | 4.0.0 |
| OpenCC | 1.4.2 |
| tqdm | 4.67.1 |
| matplotlib | 3.9.4 |
| soundfile | 0.13.1 |

原始實驗使用 NVIDIA GeForce RTX 4090。

環境中可能同時出現系統 CUDA、Conda CUDA 與 PyTorch CUDA build 等不同版本資訊。實際判斷 PyTorch 使用的 CUDA runtime 時，請以：

```python
torch.version.cuda
```

為準，不要只根據 `nvidia-smi` 顯示的 CUDA 版本判斷。

本專案執行推論時不需要 OpenAI API key。Whisper 模型由 Hugging Face 載入。

### 3.2 建立環境

以下以 Linux、Conda 與 NVIDIA GPU 為例：

```bash
conda create -n grounded-whisper-auo python=3.9.25 pip -y
conda activate grounded-whisper-auo
```

安裝 PyTorch 2.5.1 與 CUDA 11.8 build：

```bash
python -m pip install \
  torch==2.5.1 \
  torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu118
```

安裝其他主要套件：

```bash
python -m pip install \
  numpy==2.0.1 \
  transformers==4.44.2 \
  tokenizers==0.19.1 \
  huggingface-hub==0.34.4 \
  safetensors==0.5.3 \
  jiwer==4.0.0 \
  opencc==1.4.2 \
  tqdm==4.67.1 \
  matplotlib==3.9.4 \
  soundfile==0.13.1
```

上述版本依原始實驗環境整理。不同作業系統或 Python 平台可能需要額外的系統編譯工具，特別是 OpenCC 與音訊相關套件。

### 3.3 確認環境

```bash
python -m pip check
```

接著執行：

```bash
python - <<'PY'
import sys
from importlib.metadata import version

import torch
import torchaudio
from opencc import OpenCC

print("Python:", sys.version.split()[0])

for name in [
    "torch",
    "torchaudio",
    "transformers",
    "tokenizers",
    "huggingface-hub",
    "safetensors",
    "numpy",
    "jiwer",
    "opencc",
    "tqdm",
    "matplotlib",
    "soundfile",
]:
    try:
        print(f"{name}: {version(name)}")
    except Exception as exc:
        print(f"{name}: unavailable ({exc})")

print("PyTorch CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

if hasattr(torchaudio, "list_audio_backends"):
    print("Audio backends:", torchaudio.list_audio_backends())

print("OpenCC test:", OpenCC("s2t").convert("语音识别"))
PY
```

GPU 環境預期顯示：

```text
CUDA available: True
PyTorch CUDA runtime: 11.8
```

如果 WAV 無法讀取，請先確認 `soundfile` 是否安裝成功，再檢查 torchaudio backend 與系統 FFmpeg。

---

## 4. 模型版本

方法一固定使用：

```text
Model: openai/whisper-small
Revision: 973afd24965f72e36ca33b3055d56a652f456b4d
```

首次執行時會從 Hugging Face 下載模型與 processor，因此需要網路連線及足夠的模型快取空間。

模型權重不包含於本交付版本中。

---

## 5. 資料集

| 資料集 | 音訊數 | 用途 |
|---|---:|---|
| Test1 | 252 | 乾淨語音 A 組 |
| Test2 | 252 | 乾淨語音 B 組 |
| Test3 | 252 | Test1 的加噪配對 |
| Test4 | 252 | Test2 的加噪配對 |
| Q1/1hour | 419 | 一般語音測試資料 |
| Hall2206 | 2,206 | 已知幻覺條件集合 |
| Clean speech pool | 300 | 合成加噪資料使用的乾淨來源 |

Test3 與 Test1 使用相同語音內容，因此 Test3 沿用 Test1 Reference。Test4 同理，沿用 Test2 Reference。

```text
general_testsets/refs/test1_ref.txt
general_testsets/refs/test2_ref.txt
general_testsets/refs/test_1hour_ref.txt
```

Hall2206 包含：

- overlay／reverb 條件：1,749 筆
- MUSAN／UrbanSound8K 噪音條件：457 筆
- 合計：2,206 筆

定位 Hall2206 音訊時，請使用 manifest 中的 `package_file` 欄位，保留原始檔名與資料夾關係。

---

## 6. 快速執行檢查

以下指令從 Test3 抽取 3 筆，確認模型、音訊、manifest 與校準檔可以正常讀取。

這項測試只用於確認程式能夠執行，不用來判斷整體抑制效果。

```bash
python -u scripts/run_three_metric_evidence_stop.py \
  --gpu 0 \
  --model openai/whisper-small \
  --revision 973afd24965f72e36ca33b3055d56a652f456b4d \
  --detail_csv cag_results/cag_attention_mask_test3_full/cag_detail.csv \
  --clean_calibration_dir three_metric_results/paired12_v2/test1_clean \
  --window_size 32 \
  --consecutive_windows 4 \
  --minimum_tokens 12 \
  --max_loop_ngram 24 \
  --evidence_loop_max_gap 64 \
  --sample_size 3 \
  --seed 20260928 \
  --output_dir outputs/three_metric_stop \
  --tag smoke_w32_test3
```

預期輸出：

```text
outputs/three_metric_stop/smoke_w32_test3/
├── evidence_stop_detail.csv
├── evidence_stop_summary.csv
└── metadata.json
```

請先確認：

```text
errors = 0
```

同一個輸出 tag 不能重複使用。再次執行時，請改用新的 `--tag`。

`--gpu 0` 代表執行機器上的 GPU 編號，請依實際資源配置調整。

---

## 7. 方法一：Three-metric Evidence Stop

### 7.1 執行流程

1. 使用 Whisper 完整生成 baseline 輸出。
2. 對生成序列進行 teacher-forced forward，取得 Token 分布與 cross-attention。
3. 以滑動窗口觀察三項訊號：
   - 音訊涵蓋長度偏低。
   - Token 分布信心偏高。
   - Token–音訊對齊信心偏低。
4. 三項訊號中至少兩項異常，且連續達到 4 個窗口，形成 evidence risk。
5. 另外偵測精確 Token 重複循環。
6. Evidence risk 與重複循環的 decision token 相距不超過 64 個 Token 時，觸發抑制。
7. 將輸出截斷至 loop onset，移除後續重複內容。

目前版本屬於：

```text
完整生成後的 post-hoc truncation
```

也就是先完成整段生成，再分析並截斷輸出。它可以驗證抑制規則是否有效，但尚未實作成能減少生成步數與推論時間的線上 Early Stop。

### 7.2 三項指標

#### 指標一：音訊涵蓋長度

在一個 Token 窗口內，計算 cross-attention 預期音訊時間的最大值與最小值之差：

```text
duration span = max(expected time) - min(expected time)
```

若涵蓋長度過低，表示模型在連續生成多個 Token 時，沒有持續向新的音訊位置前進。

#### 指標二：Token 分布信心

根據模型下一個 Token 的機率分布計算正規化熵，再轉換為信心值：

```text
token confidence = 1 - normalized entropy
```

數值越高，代表機率集中在少數 Token。

幻覺循環中可能出現「模型很有信心，但沒有新的音訊支持」的情況，因此高信心本身不代表輸出正確。

#### 指標三：Token–音訊對齊信心

以 cross-attention 峰值位置為中心，累計前後各 2 個 encoder frames 的注意力機率質量。

數值越高，表示 Token 的注意力集中在較明確的音訊區段；數值越低，表示對齊較分散或缺乏清楚的音訊支持。

DTW 用於 Token grounding 與視覺化分析，但不是目前停止規則的直接輸入。

### 7.3 校準資料

預設校準資料位於：

```text
three_metric_results/paired12_v2/test1_clean/*/token_metrics.csv
```

目前包含 12 筆 clean cases。

不同 Window Size 會形成不同的窗口分布，因此門檻也必須重新校準，不能直接共用 W=8 的門檻。

| W | 音訊涵蓋長度 ≤ | Token 信心 ≥ | 對齊信心 ≤ |
|---:|---:|---:|---:|
| 4 | 0.398535871 | 0.992696521 | 0.324943893 |
| 8 | 1.208658121 | 0.982695317 | 0.349039263 |
| 16 | 2.610114678 | 0.972185791 | 0.358940585 |
| 32 | 5.262483187 | 0.967317065 | 0.364507036 |

程式執行時會讀取校準資料，並依指定的 `--window_size` 組成窗口及計算門檻。

這 12 筆 clean cases 同時存在於 Test1，因此 Test1 並非完全獨立於校準資料的測試集。

### 7.4 重跑 Test1–4

以下以 W=32 為例，將新結果寫入 `outputs/`，避免覆蓋原始正式結果。

```bash
for dataset in test1 test2 test3 test4
do
  python -u scripts/run_three_metric_evidence_stop.py \
    --gpu 0 \
    --model openai/whisper-small \
    --revision 973afd24965f72e36ca33b3055d56a652f456b4d \
    --detail_csv "cag_results/cag_attention_mask_${dataset}_full/cag_detail.csv" \
    --clean_calibration_dir three_metric_results/paired12_v2/test1_clean \
    --window_size 32 \
    --consecutive_windows 4 \
    --minimum_tokens 12 \
    --max_loop_ngram 24 \
    --evidence_loop_max_gap 64 \
    --seed 20260928 \
    --output_dir outputs/three_metric_stop \
    --tag "repro_w32_${dataset}" || break
done
```

雖然輸入清單位於 `cag_results/`，三指標程式仍會重新執行 Whisper baseline generation，不是直接截斷 CSV 中既有的輸出文字。

使用目前提供的輸入清單時，不需要先重新執行完整 CAG 實驗。

### 7.5 重跑 Hall2206

Hall2206 分為兩個分片，每片 1,103 筆：

```bash
for shard in 0 1
do
  python -u scripts/run_three_metric_evidence_stop.py \
    --gpu 0 \
    --model openai/whisper-small \
    --revision 973afd24965f72e36ca33b3055d56a652f456b4d \
    --detail_csv "manifests/three_metric_stop_hall2206/hall2206_shard${shard}.csv" \
    --clean_calibration_dir three_metric_results/paired12_v2/test1_clean \
    --window_size 32 \
    --consecutive_windows 4 \
    --minimum_tokens 12 \
    --max_loop_ngram 24 \
    --evidence_loop_max_gap 64 \
    --seed 20260928 \
    --output_dir outputs/three_metric_stop \
    --tag "repro_w32_hall2206_shard${shard}" || break
done
```

合併兩個分片時：

- 幻覺數、改動數及錯誤數直接相加。
- 平均 MER、平均 Output Ratio 等平均值依各分片有效樣本數加權。
- 不直接對兩個分片的平均值再做未加權平均。

若要執行 W=4、8 或 16，請修改 `--window_size`，並同步更換 tag。程式會依新的 Window Size 重新校準門檻。

---

## 8. 方法二：Attention Head Suppression

一般測試集的 Attention Head 遮罩入口位於：

```text
scripts/run_inference_testsets.py
```

程式會在 Whisper decoder self-attention 中，將指定 head 對應的 `out_proj.weight` 欄位設為零。

每個配置執行前會還原原始模型參數，因此不同 head 的測試結果不會累積影響；遮罩後的模型也不會另存為 checkpoint。

Head 編號從 0 開始。

以下執行 Test1 baseline 與 Head 6 遮罩：

```bash
python -u scripts/run_inference_testsets.py \
  --gpu 0 \
  --model openai/whisper-small \
  --sets test1 \
  --heads 6 \
  --tag_prefix handover_mask_
```

預期輸出：

```text
inference_results/handover_mask_baseline/test1_raw.txt
inference_results/handover_mask_head_06/test1_raw.txt
```

分別計算 MER：

```bash
python scripts/calculate_mer.py \
  --tag handover_mask_baseline \
  --sets test1

python scripts/calculate_mer.py \
  --tag handover_mask_head_06 \
  --sets test1
```

完整參數可透過以下指令查看：

```bash
python scripts/run_inference_testsets.py --help
```

目前程式可重現一般測試集的 Attention Head mask 評估。

簡報中的完整幻覺集 Head Scan、Head 6 微調訓練及微調 checkpoint 結果，屬於另一階段的實驗內容，不由上述遮罩程式單獨重現。

---

## 9. 評估注意事項

### 9.1 MER 統計方式

三指標摘要中的 `mean_mer_*` 是平均逐筆 MER。

Substitution、Deletion 與 Insertion rate 則以整體 Reference 單位數進行彙整。兩者的統計方式不同，不應直接視為相同形式的平均值。

### 9.2 Hall2206 的 MER

Hall2206 正式分片沒有完整的 `gt_text`。

若結果中顯示：

```text
MER = 0
```

這是程式在缺少 Reference 時的預設處理值，不代表辨識完全正確。

Hall2206 主要解讀以下指標：

- 長輸出數量
- Hallucination rate
- Output Ratio
- 抑制觸發數量
- 執行錯誤數量

### 9.3 實驗錯誤

整理結果前，請先檢查：

```text
error
errors
```

不應將程式失敗後產生的空輸出視為成功抑制。

### 9.4 結果比較

比較不同實驗結果時，應同時確認：

- 模型名稱與 revision
- Python 與套件版本
- 解碼設定
- Window Size
- 校準資料
- Evidence Gate 條件
- Loop 偵測條件
- 隨機種子
- 輸入 manifest
- `metadata.json`
- baseline 是否由同次實驗重新生成

---

## 10. 研究限制

1. 長度比例門檻主要辨識長輸出幻覺，無法涵蓋所有語意錯誤。
2. 三指標門檻目前由 12 筆 clean cases 校準。
3. 校準資料與 Test1 部分重疊。
4. Window Size 由目前的測試結果進行比較，尚未完成完全獨立的未見資料驗證。
5. 現行 Evidence Stop 是 post-hoc truncation，不會減少 Whisper 已執行的生成步數。
6. Hall2206 缺少完整 Reference，因此不適合用來比較正式 MER。
7. 方法二目前提供一般測試集的 Attention Head mask 評估入口，完整 Head Scan 與微調流程需配合原實驗紀錄解讀。

---

## 11. 結果檔案

主要結果摘要：

```text
three_metric_stop_results/window_ablation_summary/window_key_comparison.csv
three_metric_stop_results/window_ablation_summary/window_dataset_summary.csv
```

三個案例的指標摘要：

```text
three_metric_results/paired12_v2/case_plots_w8/case_metric_summary.csv
```

正式執行後，每個實驗目錄通常包含：

```text
evidence_stop_detail.csv
evidence_stop_summary.csv
metadata.json
```

其中：

- `evidence_stop_detail.csv`：逐筆輸出、觸發位置與評估結果。
- `evidence_stop_summary.csv`：整體幻覺數、MER、Output Ratio 與錯誤統計。
- `metadata.json`：模型、參數、門檻、執行環境與資料來源。

---

## 12. 實驗重現紀錄

重新執行實驗時，請保留：

- 模型名稱與 revision
- Python 與套件版本
- 完整執行參數
- Window Size
- 校準門檻
- 隨機種子
- 輸入 manifest
- `metadata.json`
- 程式版本或 Git commit hash

上述資訊用於確認不同批次的實驗結果是否具有可比性。