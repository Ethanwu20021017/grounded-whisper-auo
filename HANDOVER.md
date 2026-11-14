# Grounded-Whisper 交接說明

本文件說明本次交付內容、正式結果位置，以及程式與 2026/11/06 簡報的對應關係。

環境安裝、套件版本與執行指令統一整理於 [README.md](README.md)。

交付內容沿用原實驗的主要目錄結構，方便接手人員核對程式、資料清單、校準條件與實驗結果。本文所有路徑皆以專案根目錄為基準。

所有參數的設定都記錄在 SETTINGS.md。

---

## 1. 建議閱讀順序

| 需求 | 對應位置 |
|---|---|
| 了解研究內容與主要成果 | README「主要結果」 |
| 安裝環境與確認 GPU | README「環境與安裝」 |
| 確認程式能否執行 | README「快速執行檢查」 |
| 查看 W=4／8／16／32 比較 | `three_metric_stop_results/window_ablation_summary/` |
| 查看 W=8 正式結果 | `three_metric_stop_results/formal_*/` |
| 查看 W=4／16／32 結果 | `three_metric_stop_results/ablation_w16_*/`、`ablation_w32_*/` |
| 查看三個簡報案例 | `three_metric_results/paired12_v2/case_plots_w8/` |
| 查看 Head 6 遮罩方式 | `scripts/run_inference_testsets.py` 的 `apply_head_mask()` |
| 了解方法二的重現範圍 | 本文件「方法二交付內容」 |
| 對照簡報頁面與結果檔案 | 本文件「簡報對照」 |

---

## 2. 交付資料

### 2.1 音訊與 Reference

| 目錄 | 音訊數 | 說明 |
|---|---:|---|
| `general_testsets/test1/` | 252 | 乾淨語音 A 組 |
| `general_testsets/test2/` | 252 | 乾淨語音 B 組 |
| `general_testsets/test3/` | 252 | Test1 的加噪配對 |
| `general_testsets/test4/` | 252 | Test2 的加噪配對 |
| `general_testsets/q1_1hour/` | 419 | Q1／1hour 一般語音測試集 |
| `hallucination_testset/v2_n300_overlay_reverb/` | 1,749 | Overlay／reverb 幻覺條件 |
| `hallucination_testset/new_noise_musan_urbansound8k/` | 457 | MUSAN／UrbanSound8K 噪音條件 |
| `clean_speech_300/audio_by_speaker/` | 300 | 合成加噪資料使用的乾淨語音來源 |

`general_testsets/` 共包含：

- 1,427 個 WAV。
- 3 份 Reference。
- 合計 1,430 個檔案。

`clean_speech_300/` 共包含：

- 300 個 WAV。
- 1 份乾淨語音清單。
- 合計 301 個檔案。

Test3 與 Test1 使用相同語音內容，因此 Test3 沿用 Test1 Reference。Test4 同理，沿用 Test2 Reference。

Reference 位於：

```text
general_testsets/refs/test1_ref.txt
general_testsets/refs/test2_ref.txt
general_testsets/refs/test_1hour_ref.txt
```

### 2.2 主要 Manifest

| Manifest | 筆數 | 用途 |
|---|---:|---|
| `manifests/hallucination_testset_manifest.csv` | 2,206 | 完整幻覺條件集 |
| `manifests/hallucination_v2_manifest.csv` | 1,749 | Overlay／reverb 子集合 |
| `manifests/hallucination_new_noise_manifest.csv` | 457 | MUSAN／UrbanSound8K 子集合 |
| `manifests/general_testsets_manifest.csv` | 1,427 | 一般測試音訊 |
| `manifests/clean_speech_300_manifest.csv` | 300 | 乾淨語音來源 |
| `manifests/cag_current_hallucination_manifest.csv` | 2,061 | 目前固定版本重新推論後，仍符合長輸出條件的集合 |
| `manifests/evidence_stop_paired12/test1_clean12.csv` | 12 | 配對 clean cases |
| `manifests/evidence_stop_paired12/test3_hall12.csv` | 12 | 配對 noisy hallucination cases |
| `manifests/three_metric_stop_hall2206/hall2206_shard0.csv` | 1,103 | Hall2206 分片 0 |
| `manifests/three_metric_stop_hall2206/hall2206_shard1.csv` | 1,103 | Hall2206 分片 1 |

資料一致性檢查結果如下：

- Manifest 指向的音訊檔案均存在。
- 各 Manifest 內沒有重複的音訊路徑。
- Hall2206 的兩個分片各包含 1,103 筆。
- 兩個 Hall2206 分片之間沒有重複路徑。
- 兩個分片合計為 2,206 筆。

定位音訊時，請以 Manifest 中的 `package_file` 欄位為準，不需依賴原實驗機器的絕對路徑。

---

## 3. 程式分工

所有主要程式位於 `scripts/`。

| 程式 | 用途 |
|---|---|
| `scripts/run_hallucination_test.py` | 幻覺條件集逐筆推論、長輸出率與 MER 計算 |
| `scripts/run_inference_testsets.py` | 一般測試集推論、單一 Head 與 Head 組合遮罩 |
| `scripts/calculate_mer.py` | 文字正規化、Reference 配對與 MER 計算 |
| `scripts/audit_baseline_repro.py` | 比較重新推論與 Manifest 中的 baseline 統計 |
| `scripts/run_three_metric_grounding.py` | 擷取三指標、cross-attention、時間對齊與圖表 |
| `scripts/run_three_metric_evidence_stop.py` | 三指標 Evidence Gate 加精確重複循環的輸出截斷 |
| `scripts/run_token_grounding.py` | 早期 Token grounding 訊號擷取 |
| `scripts/summarize_token_grounding.py` | 早期 paired grounding 結果彙整 |
| `scripts/analyze_hallucination_onsets.py` | 依 Reference-guided onset 比較幻覺前後訊號 |
| `scripts/run_cag_lite.py` | 計算原始與反事實音訊的 CAG 指標 |
| `scripts/analyze_cag_lite.py` | CAG 分布、AUROC、AUPRC 與 F1 分析 |
| `scripts/compare_attention_mask_ablation.py` | 比較傳入與未傳入 audio attention mask 的結果 |
| `scripts/run_cag_suppression.py` | CAG 門控的限制重複解碼 |
| `scripts/run_cag_contrastive.py` | CAG 門控的反事實對比解碼 |
| `scripts/run_evidence_stop.py` | 第一版 Evidence Stop |
| `scripts/run_evidence_stop_compare.py` | Baseline、限制解碼與舊版 Evidence Stop 的比較 |
| `scripts/run_cag_lite_before_attention_mask_20260825.py` | CAG 早期版本備份，不作為目前主要執行入口 |

### 3.1 三種容易混淆的功能

#### Attention Head Suppression

遮蔽 Whisper decoder self-attention 中指定 Head 對應的輸出投影。

主要程式：

```text
scripts/run_inference_testsets.py
```

#### Audio Attention Mask

標示音訊特徵中的有效區域與 Padding 範圍，避免模型將 Padding 視為有效音訊。

這是模型輸入處理的一部分，不等同於 Attention Head Suppression。

#### CAG Suppression

先使用 CAG Gate 選出高風險樣本，再對通過 Gate 的樣本執行限制重複解碼或反事實對比解碼。

主要程式：

```text
scripts/run_cag_suppression.py
scripts/run_cag_contrastive.py
```

`suppression_results/` 主要保存 CAG 門控解碼與反事實對比解碼結果，不是 Attention Head 6 微調結果。

---

## 4. 方法一正式結果

### 4.1 W=8 原始正式設定

#### Test1–4

```text
three_metric_stop_results/formal_three_metric_test1_v1/
three_metric_stop_results/formal_three_metric_test2_v1/
three_metric_stop_results/formal_three_metric_test3_v1/
three_metric_stop_results/formal_three_metric_test4_v1/
```

#### Hall2206

```text
three_metric_stop_results/formal_hall2206_shard0_v1/
three_metric_stop_results/formal_hall2206_shard1_v1/
```

| 資料集 | 長輸出：前 → 後 | 平均逐筆 MER：前 → 後 | Baseline 正常輸出改動 |
|---|---:|---:|---:|
| Test1 | 0 → 0 | 0.2904 → 0.2904 | 0 / 252 |
| Test2 | 1 → 0 | 0.3576 → 0.3259 | 0 / 251 |
| Test3 | 12 → 4 | 0.8291 → 0.6197 | 1 / 240 |
| Test4 | 0 → 0 | 0.4095 → 0.4095 | 0 / 252 |
| Hall2206 | 2,061 → 545 | 不適用 | 7 / 145 |

Hall2206 的 145 筆 baseline 非長輸出樣本中，有 7 筆在抑制後被修改，改動率為 4.83%。

W=8 在 Hall2206 共觸發 1,527 筆抑制。觸發筆數與成功消除長輸出的筆數不同，原因包括：

- 部分被截斷的輸出原本未超過長度比例門檻。
- 部分輸出在截斷後仍超過長度比例門檻。
- 觸發條件判斷的是音訊證據與重複循環，不是直接判斷 Output Ratio。

Hall2206 沒有完整 Reference，因此不以該集合的 MER 作為辨識品質結論。

### 4.2 W=4、16、32 消融實驗

每個 Window Size 都包含：

- Test1
- Test2
- Test3
- Test4
- Hall2206 shard 0
- Hall2206 shard 1

因此每個 Window Size 包含 6 組執行結果。

結果目錄：

```text
three_metric_stop_results/ablation_w4_*/
three_metric_stop_results/ablation_w16_*/
three_metric_stop_results/ablation_w32_*/
```

名稱包含：

```text
failed_cuda_gpu_busy
```

的目錄是早期執行失敗後留下的紀錄，不作為正式結果來源。

Window Size 比較總表位於：

```text
three_metric_stop_results/window_ablation_summary/window_key_comparison.csv
three_metric_stop_results/window_ablation_summary/window_dataset_summary.csv
```

### 4.3 每次執行產生的檔案

| 檔案 | 內容 |
|---|---|
| `evidence_stop_detail.csv` | 每筆 baseline、截斷結果、觸發位置、錯誤與執行時間 |
| `evidence_stop_summary.csv` | 各 variant 的樣本數、長輸出數、MER、Output Ratio 與改動率 |
| `metadata.json` | 模型 revision、Window Size、門檻、校準資料及執行設定 |

`evidence_stop_detail.csv` 採長表格式：

- 252 筆音訊產生 504 列，每筆各有 `baseline` 與 `three_metric_stop`。
- 1,103 筆音訊產生 2,206 列。
- 檢查資料唯一性時，使用 `sample_key + variant`。

W=8 正式結果共 6 組，W=4、16、32 各 6 組，合計 24 組。

這 24 組結果均完成下列一致性檢查：

- 樣本數與 Summary 一致。
- 錯誤數與 Summary 一致。
- 長輸出數與 Summary 一致。
- 輸出改動數與 Summary 一致。
- 正式結果目錄均包含 Detail、Summary 與 Metadata。

這項檢查確認既有結果檔案的內部一致性，不代表重新執行了一次完整模型推論。

---

## 5. 校準資料與案例

### 5.1 校準資料

三指標門檻的 Clean 校準資料位於：

```text
three_metric_results/paired12_v2/test1_clean/*/token_metrics.csv
```

目前共有 12 筆 clean cases。

不同 Window Size 形成的有效 Clean Windows 數量如下：

| Window Size | Clean Windows |
|---:|---:|
| 4 | 773 |
| 8 | 725 |
| 16 | 629 |
| 32 | 437 |

對應門檻如下：

| Window Size | 音訊涵蓋長度 ≤ | Token 信心 ≥ | 對齊信心 ≤ |
|---:|---:|---:|---:|
| 4 | 0.398535871 | 0.992696521 | 0.324943893 |
| 8 | 1.208658121 | 0.982695317 | 0.349039263 |
| 16 | 2.610114678 | 0.972185791 | 0.358940585 |
| 32 | 5.262483187 | 0.967317065 | 0.364507036 |

這 12 筆 clean cases 同時位於 Test1 中，因此 Test1 並非完全獨立於校準資料的測試集。

重現現有結果時，請維持原始校準資料。若改用新的 Calibration Split，應將結果視為另一組實驗條件。

### 5.2 三個簡報案例

案例圖與數值摘要位於：

```text
three_metric_results/paired12_v2/case_plots_w8/
```

| 案例 Stem | Reference-guided onset | 簡報頁碼 |
|---|---:|---:|
| `common_voice_zh-TW_17370450_260` | 11 | 8 |
| `common_voice_zh-TW_17877904_41` | 55 | 9 |
| `common_voice_zh-TW_17419479_33` | 5 | 10 |

Onset 使用內容 Token 的 0-based index。

Reference-guided onset 是依據 Reference 與模型輸出進行分析後標記的幻覺起點，用於比較幻覺前後的三項指標。它不是模型在推論時能取得的正確答案，也不是目前 Evidence Stop 的直接輸入。

相關材料：

```text
hallucination_onset_labels.csv
token_grounding_results/paired12/analysis/hallucination_onset_labels.csv
three_metric_results/paired12_v2/analysis/
```

兩份 `hallucination_onset_labels.csv` 的標註內容相同。

現有資料包含：

- 三指標群組摘要。
- 規則比較結果。
- 三個案例的數值表。
- 三個案例的視覺化圖表。

`scripts/summarize_token_grounding.py` 屬於較早期的 Token grounding 分析流程，不是目前所有三指標報告與案例圖的統一生成入口。

#### 幻覺條件與案例標註

| 檔案 | 用途 |
|---|---|
| `hallucinated_conditions_v2.csv` | 保存 Overlay／Reverb 子集合的原始幻覺條件與篩選紀錄。 |
| `hallucinated_conditions_new_noise.csv` | 保存 MUSAN／UrbanSound8K 噪音子集合的原始幻覺條件與篩選紀錄。 |
| `hallucination_onset_labels.csv` | 保存配對案例的 Reference-guided 幻覺起點，供三指標前後比較與案例圖使用。 |

正式執行完整幻覺測試時，仍以
`manifests/hallucination_testset_manifest.csv`
作為統一輸入；上述檔案主要保留資料建立與案例分析的依據。

---

## 6. 方法二交付內容

### 6.1 現有程式可執行的內容

目前程式包含：

- 一般測試集 baseline 推論。
- 個別 Attention Head 遮罩。
- 多個 Attention Head 組合遮罩。
- 每個配置開始前還原原始模型參數。
- 透過 `--model` 指定本機模型或 checkpoint。
- 一般測試集的 MER 評估。
- 幻覺條件集的長輸出率與 MER 評估。

一般測試集的 Head Mask 入口位於：

```text
scripts/run_inference_testsets.py
```

幻覺條件集評估入口位於：

```text
scripts/run_hallucination_test.py
```

### 6.2 簡報中其他方法二實驗

簡報第 20、21 頁包含：

- Decoder self-attention Head Scan。
- Head 6 遮罩結果。
- Head 6 微調結果。
- 約 87 小時噪音資料訓練。
- Epoch 3、5、8 的比較。
- UrbanSound8K 空噪音評估。

目前程式可重現一般測試集的 Head Mask 評估；完整 Head Scan、Head 6 微調訓練與 checkpoint 評估，需搭配原實驗的訓練程式、資料清單、超參數及 checkpoint。

因此，簡報中的方法二結果應視為既有實驗紀錄，不應假設只執行 `run_inference_testsets.py` 即可完整重現所有數字。

完整重現方法二時需要保留下列條件：

- Head 編號。
- Head 作用的 Decoder Layers。
- 修改的 Q／K／V／O 參數範圍。
- 模型凍結方式。
- 訓練資料清單。
- No-label Target 定義。
- Random Seed。
- Optimizer。
- Learning Rate。
- Epoch 與 Global Step 對應。
- 使用的 checkpoint。

---

## 7. 簡報對照

報告檔：

```text
1106_友達報告_承恩v2.pptx
```

| 頁碼 | 主題 | 對應材料 |
|---|---|---|
| 1–3 | 題目、方法一與研究問題 | README、資料集說明與案例分析 |
| 4 | Evidence Gate 與 Exact Loop | `scripts/run_three_metric_evidence_stop.py`、正式結果的 `metadata.json` |
| 5 | 資料設計 | `manifests/`、`general_testsets/`、`hallucination_testset/` |
| 6 | 三指標定義 | `scripts/run_three_metric_grounding.py`、`scripts/run_three_metric_evidence_stop.py` |
| 7 | Clean 與幻覺區段的共同訊號 | `three_metric_results/paired12_v2/analysis/group_metric_summary.csv` |
| 8–10 | 三個案例 | `three_metric_results/paired12_v2/case_plots_w8/` |
| 11 | 評估設計 | Test1–4、Hall2206 Manifest 與 README 的評估定義 |
| 12 | W=8 一般測試結果 | `three_metric_stop_results/formal_three_metric_test*_v1/evidence_stop_summary.csv` |
| 13 | W=8 Hall2206 結果 | `three_metric_stop_results/formal_hall2206_shard{0,1}_v1/evidence_stop_summary.csv` |
| 14 | Window Size 消融 | `three_metric_stop_results/window_ablation_summary/`、各 `ablation_w*_*/` |
| 15–16 | 設定選擇、結論與限制 | Window Size 比較表、README「研究限制」 |
| 17–19 | 方法二、資料蒐集與訓練設計 | `scripts/run_inference_testsets.py`、`scripts/run_hallucination_test.py`、實驗報告 |
| 20 | Attention Head Scan | 一般測試集 Head Mask 程式與既有實驗報告 |
| 21 | Head 6 微調 | 既有微調與評估結果 |
| 22 | 結語 | 專案結果總結 |

閱讀第 6 頁時，Alignment Confidence 應以程式定義為準：它加總 Attention 峰值附近的機率質量；音訊預期時間則用於計算 Duration Span。

第 4、16 頁涉及停止機制。目前程式採用完整生成後的 Post-hoc Truncation；線上 Early Stop 是將此規則移至生成過程中的後續延伸方向。

---

## 8. 結果核對原則

1. 先確認 Summary 中的 `errors=0`，再比較方法效果。
2. Test1–4 每組應有 252 筆音訊。
3. Hall2206 兩個分片各有 1,103 筆。
4. 比較結果時，應確認模型 revision、Window Size、門檻、解碼設定及 Audio Attention Mask 設定一致。
5. 缺少 Reference 的 MER 不納入辨識品質結論。
6. Mean MER 是平均逐筆值；Corpus-level Error Rate 使用總 Reference 單位數，兩者分開解讀。
7. 「正常輸出未改動」是目前測試樣本上的觀察，不代表所有場域都不會發生誤截斷。
8. 重新執行時使用新的 Output Directory 或 Tag，保留既有正式結果。
9. Metadata 中的舊機器絕對路徑只用於記錄資料來源；在其他環境執行時，應使用 README 中的相對路徑配置。

若重新執行後得到不同結果，請先保留新的：

```text
evidence_stop_detail.csv
evidence_stop_summary.csv
metadata.json
```

再依序比較：

- 模型名稱與 revision。
- Python 與套件版本。
- Baseline 生成文字。
- Window Size。
- 校準門檻。
- 有效樣本數。
- Random Seed。
- 解碼參數。
- Audio Attention Mask。
- 輸入 Manifest。

---

## 9. 環境與結果紀錄

README 中的核心環境版本整理自原實驗环境。

較早期的環境紀錄位於：

```text
teacher_report_20260826/environment_20260824.txt
```

本次交付內容包括：

- 主要實驗程式。
- 測試資料與 Reference。
- Manifest。
- 三指標校準資料。
- 正式實驗結果。
- Window Size 消融結果。
- 案例分析。
- Metadata。
- 實驗報告。

以下內容不屬於本次可直接重現的交付範圍：

- Whisper 模型下載快取。
- Head 6 微調 checkpoint。
- Head 6 完整微調訓練流程。
- Python Cache。
- 暫存檔與失敗執行產生的不完整目錄。

`experiment_logs/` 中的內容用於追蹤過往執行狀況；正式結果應以各結果目錄中的 `evidence_stop_detail.csv`、`evidence_stop_summary.csv` 與 `metadata.json` 為準。