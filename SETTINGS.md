# 實驗程式參數說明

本文件整理 `scripts/` 下 17 支 Python 程式的重要參數，說明預設值、調整用途、可能影響與執行方式。

參數分為兩類：

- **命令列參數**：例如 `--window_size 16`，執行時直接指定。
- **程式內設定**：例如 `RATIO_THRESHOLD = 2.0`，目前沒有對應的命令列選項，需要修改程式才能調整。

以下說明依目前原始碼整理。參數調整的方向可以由判斷式推知，但是否改善辨識品質，仍需在相同資料與評估條件下比較。

## 使用前先確認

所有範例都從專案根目錄執行：

```bash
cd /mnt/usr1/ethan1017/audio_package
```

範例會產生結果檔，請使用新的輸出目錄或 tag。部分程式會拒絕使用已存在的實驗目錄，其他程式則可能直接覆寫檔案。

只有 CAG-lite 系列提供 `--resume`，不能將這個參數套用到其他程式。

建議每次固定模型、資料、revision 與 seed，只改一組相關參數。先確認小批次正常，再進行完整評估。

| 想比較的內容 | 主要入口 |
|---|---|
| 三指標窗口、門檻與截斷條件 | `run_three_metric_evidence_stop.py` |
| 舊版 attention 證據門檻 | `run_evidence_stop.py` |
| 限制解碼與舊版 Evidence Stop 比較 | `run_evidence_stop_compare.py` |
| 單一或組合 Attention Head 遮罩 | `run_inference_testsets.py` |
| 幻覺條件集評估 | `run_hallucination_test.py` |
| MER 與正規化 | `calculate_mer.py` |
| 反事實音訊擾動 | `run_cag_lite.py` |
| CAG gate | `run_cag_suppression.py`、`run_cag_contrastive.py` |
| 對比解碼強度 | `run_cag_contrastive.py` |
| Token 對齊與平滑分析 | 兩支 grounding 程式 |
| 既有結果的彙整與比較 | 其餘分析程式 |

本文件中的 `None` 或「不指定」表示省略該參數，不是在指令中輸入文字 `None`。布林選項如 `--q1`、`--resume`，直接加上選項即可，不需再接 `True`。

---

## 1. `run_three_metric_evidence_stop.py`

目前三指標方法的主要入口。

程式先完成 Whisper baseline generation，再取得 token 分布與 cross-attention。當三指標 evidence 與精確重複循環符合條件時，截斷至 loop onset。

目前是生成後截斷，不是線上 Early Stop。調整偵測參數不會減少已完成的 baseline 生成步數。

### 模型、資料與輸出

| 參數 | 預設值 | 用途與調整影響 |
|---|---|---|
| `--gpu` | `0` | 使用的 GPU 編號，主要改變執行裝置。 |
| `--model` | `openai/whisper-small` | 模型名稱或 checkpoint 路徑。更換模型會改變 token 與 attention 分布，原校準門檻不宜直接沿用。 |
| `--revision` | `973afd24965f72e36ca33b3055d56a652f456b4d` | 固定模型與 processor 版本。重現既有結果時應保留。 |
| `--detail_csv` | 必填 | 音訊清單與來源結果，需含程式使用的樣本、路徑、GT 與輸出欄位。 |
| `--tag` | 必填 | 實驗名稱。輸出為 `output_dir/tag/`，已存在會停止。 |
| `--output_dir` | `three_metric_stop_results/` | 結果根目錄，新實驗建議使用 `outputs/` 下的新位置。 |
| `--clean_calibration_dir` | `three_metric_results/paired12_v2/test1_clean` | 讀取各樣本子目錄內的 `token_metrics.csv`，計算 clean 門檻。 |

相對路徑由這支程式解析為專案根目錄下的位置。

### 選樣

| 參數 | 預設值 | 用途與調整影響 |
|---|---|---|
| `--stem` | 不指定 | 只處理指定 stem，需恰好對應一筆有效資料。指定後不再套用 label、排序與 sample size。 |
| `--label` | `all` | 可選 `all`、`hallucination`、`normal`，依輸入的 `current_is_hallucination` 篩選。 |
| `--selection` | `random` | `random` 依 seed 打亂；`highest_ratio` 按來源 `output_ratio` 由高至低排序。 |
| `--sample_size` | 不限制 | 取篩選及排序後的前 N 筆。 |
| `--seed` | `20260928` | 控制 random 選樣順序，不代表已設定所有 GPU 計算的決定性。 |

程式先略過來源 `error` 非空的列。Label 使用的是來源分類，不是本次重新生成後的分類。

布林分類目前以字串 `true` 判斷，大小寫不拘；其他內容不會視為 true。因此使用 normal 篩選前，應確認欄位完整，避免將缺值誤當正常樣本。

### 偵測參數

| 參數 | 預設值 | 用途與調整影響 |
|---|---|---|
| `--window_size` | `8` | 每個窗口的內容 token 數，滑動步長為 1。加大會改變觀察尺度及校準門檻，不一定更保守或更靈敏。 |
| `--consecutive_windows` | `4` | Evidence 需連續成立的窗口數。加大要求異常更持續，但可能漏掉較短循環。 |
| `--minimum_tokens` | `12` | 窗口結束位置至少累積的內容 token 數。提高會限制早期 evidence；不是截斷後保留 token 數的下限。 |
| `--duration_threshold` | clean 窗口第 5 百分位 | 音訊時間跨度 `<=` 此值為異常。其他條件固定時，提高會放寬這項判斷。 |
| `--token_confidence_threshold` | clean 窗口第 95 百分位 | 窗口平均 token 分布信心 `>=` 此值為異常。降低會放寬這項判斷。 |
| `--alignment_threshold` | clean 窗口第 5 百分位 | 窗口平均 alignment confidence `<=` 此值為異常。提高會放寬這項判斷。 |
| `--max_loop_ngram` | `24` | 搜尋的最大重複片語長度，單位為 token。加大可涵蓋較長片語，也可能改變最早找到的 loop。 |
| `--evidence_loop_max_gap` | `64` | Evidence 與 loop 的 decision token 絕對位置差距上限。提高允許兩者相距更遠。 |

三項指標至少兩項異常，才算一個異常窗口。

目前 loop 判定為：

- 單一 token 連續出現三次。
- 長度 2 到 `max_loop_ngram` 的片語連續出現兩次。
- 使用 token ID 完全相等，不做語意或模糊比對。

「至少兩項異常」、上述重複次數及完全相等規則，都屬於程式內設定，沒有 CLI 選項。

### 觸發邏輯的限制

程式分別取得第一個符合條件的 evidence 與第一個 loop，再比較兩者距離。

若兩者距離超過 gap，不會繼續搜尋後面的其他組合。因此，放寬 evidence 門檻、改變窗口或擴大 loop 搜尋範圍，可能改變最早偵測位置，最終觸發數不保證單調增加。

另外，觸發後回退的是 loop onset，不是 evidence 決策位置。因此即使提高 minimum tokens，也不代表一定保留同樣多的輸出。

### Window 與校準門檻

既有 12 筆 clean calibration 得到：

| W | Duration ≤ | Token confidence ≥ | Alignment confidence ≤ |
|---:|---:|---:|---:|
| 4 | 0.398535871 | 0.992696521 | 0.324943893 |
| 8 | 1.208658121 | 0.982695317 | 0.349039263 |
| 16 | 2.610114678 | 0.972185791 | 0.358940585 |
| 32 | 5.262483187 | 0.967317065 | 0.364507036 |

這些數字是既有資料的校準結果，不是 CLI 寫死的預設常數。

程式會依 W 重新組成 clean windows。即使三個門檻都手動指定，目前仍會先讀 calibration，不能省略校準資料。

Window、連續窗口及 token 數請使用正整數，gap 使用非負整數。現有程式未對所有不合理輸入提供完整檢查。

### 範例

```bash
python -u scripts/run_three_metric_evidence_stop.py \
  --gpu 0 \
  --detail_csv cag_results/cag_attention_mask_test3_full/cag_detail.csv \
  --clean_calibration_dir three_metric_results/paired12_v2/test1_clean \
  --window_size 16 \
  --consecutive_windows 4 \
  --minimum_tokens 12 \
  --max_loop_ngram 24 \
  --evidence_loop_max_gap 64 \
  --sample_size 5 \
  --seed 20260928 \
  --output_dir outputs/parameter_review \
  --tag three_metric_w16_test3
```

---

## 2. `run_evidence_stop.py`

較早期的 Evidence Stop，選樣與 loop 流程類似三指標版本，但 evidence 使用：

1. 音訊時間跨度低。
2. Attention entropy 高。
3. 最大 attention 值低。

這裡的 entropy 是音訊 attention 分布的熵，不是 token 詞彙分布信心。兩版門檻不能混用。

### 與第 1 節相同的參數

```text
--gpu 0
--model openai/whisper-small
--revision 973afd24965f72e36ca33b3055d56a652f456b4d
--detail_csv（必填）
--tag（必填）
--stem（不指定）
--label all
--selection random
--sample_size（不限制）
--seed 20260928
--window_size 8
--consecutive_windows 4
--minimum_tokens 12
--max_loop_ngram 24
--evidence_loop_max_gap 64
```

它們的選樣、第一個 evidence／loop 配對及截斷行為，依第 1 節說明。

### 不同的參數

| 參數 | 預設值 | 用途與調整影響 |
|---|---|---|
| `--output_dir` | `evidence_stop_results/` | 舊版結果根目錄。 |
| `--clean_calibration_dir` | `token_grounding_results/paired12/test1_clean` | 需包含 attention entropy 與 max attention 等舊版欄位。 |
| `--audio_span_threshold` | clean 窗口第 5 百分位 | 跨度 `<=` 門檻時異常；提高較容易成立。 |
| `--entropy_threshold` | clean 窗口第 95 百分位 | 平均 attention entropy `>=` 門檻時異常；降低較容易成立。 |
| `--max_attention_threshold` | clean 窗口第 5 百分位 | 平均 max attention `<=` 門檻時異常；提高較容易成立。 |

這支程式沒有 `--duration_threshold`、`--token_confidence_threshold` 或 `--alignment_threshold`。

```bash
python -u scripts/run_evidence_stop.py \
  --gpu 0 \
  --detail_csv manifests/evidence_stop_paired12/test3_hall12.csv \
  --clean_calibration_dir token_grounding_results/paired12/test1_clean \
  --window_size 8 \
  --consecutive_windows 6 \
  --output_dir outputs/parameter_review \
  --tag legacy_evidence_c6
```

---

## 3. `run_evidence_stop_compare.py`

比較四種流程：

- Baseline。
- 限制解碼。
- Baseline 加舊版 Evidence Stop。
- 限制解碼加舊版 Evidence Stop。

使用的是 `run_evidence_stop.py` 核心函式，不是三指標版本。

### 命令列參數

支援第 2 節「與第 1 節相同的參數」所列選項，預設值相同，另外提供：

| 參數 | 預設值 | 說明 |
|---|---|---|
| `--output_dir` | `evidence_stop_results/` | 比較結果根目錄。 |
| `--clean_calibration_dir` | `token_grounding_results/paired12/test1_clean` | 舊版 evidence 門檻均由此重新校準。 |

這支比較程式沒有三個 evidence 門檻的手動覆寫選項。

### 程式內設定

```python
CONSTRAINED_KWARGS = {
    "no_repeat_ngram_size": 3,
    "repetition_penalty": 1.15,
}
```

| 設定 | 調整影響 |
|---|---|
| `no_repeat_ngram_size` | 禁止已出現的 token n-gram 再次生成。較小的 n 通常更容易限制正常重複用語；不是越大限制越強。 |
| `repetition_penalty` | 1.0 表示不施加此項懲罰；大於 1 時更不偏好已出現的 token，也可能影響正常用詞。 |

這兩項目前不能透過同名 CLI 參數調整。

```bash
python -u scripts/run_evidence_stop_compare.py \
  --gpu 0 \
  --detail_csv manifests/evidence_stop_paired12/test3_hall12.csv \
  --window_size 8 \
  --consecutive_windows 4 \
  --output_dir outputs/parameter_review \
  --tag legacy_four_way
```

---

## 4. `run_inference_testsets.py`

一般測試集推論與 Attention Head 遮罩入口。

| 參數 | 預設值 | 用途與調整影響 |
|---|---|---|
| `--gpu` | `0` | 使用的 GPU。現有實作固定使用 float16，重現時建議使用 GPU。 |
| `--model` | 不指定，實際使用 `openai/whisper-small` | 可改為 checkpoint。沒有 `--revision` 選項。 |
| `--data_dir` | `general_testsets/` | 測試集根目錄。 |
| `--output_dir` | `inference_results/` | 原始轉錄輸出根目錄。 |
| `--tag_prefix` | 空字串 | 加在 baseline 與單 head 的輸出名稱前。 |
| `--sets` | `test1 test2 test3 test4` | 選擇一個或多個一般測試集。 |
| `--q1` | 關閉 | 額外處理 `q1_1hour/`，不是取代 sets。 |
| `--heads` | 不指定 | 額外測試指定 heads，每個 head 分開執行。 |
| `--all_heads` | 關閉 | 額外測試全部 decoder attention heads；與 heads 同時指定時，以 all heads 為準。 |
| `--combos` | 不指定 | 額外測試同時遮蔽多個 heads 的組合。 |

使用方式：

- `--heads 5 6`：兩次單 head 測試。
- `--combos 5,6`：一次同時遮蔽 Head5、Head6。
- 不論指定 heads、all heads 或 combos，程式都包含 baseline。
- Head 編號從 0 開始；Whisper-small 為 0–11。
- 每個配置開始前都還原原始權重。
- 遮罩作用於每一層 decoder self-attention 的 `out_proj.weight` 對應欄位。
- 目前未完整檢查 head 編號範圍，請自行確認。

組合輸出名稱不會套用 tag prefix，例如 `5,6` 會輸出至 `combo_05_06/`。不同實驗建議使用不同 output dir，避免覆寫。

### 單 head

```bash
python -u scripts/run_inference_testsets.py \
  --gpu 0 \
  --sets test1 \
  --heads 6 \
  --tag_prefix param_review_ \
  --output_dir outputs/head_review
```

輸出：

```text
outputs/head_review/param_review_baseline/
outputs/head_review/param_review_head_06/
```

### 組合

```bash
python -u scripts/run_inference_testsets.py \
  --gpu 0 \
  --sets test1 \
  --combos 5,6 5,9 \
  --output_dir outputs/head_combo_review
```

遮蔽更多 heads 不保證更好。應同時觀察 MER、空輸出與正常語音變化，避免將模型辨識能力受損誤認為抑制成功。

---

## 5. `run_hallucination_test.py`

對 manifest 音訊逐筆生成，計算長輸出率與 MER。

| 參數 | 預設值 | 用途與調整影響 |
|---|---|---|
| `--gpu` | `0` | 使用的 GPU。 |
| `--model` | `openai/whisper-small` | 模型或 checkpoint；沒有 revision 選項。 |
| `--manifest` | `manifests/hallucination_testset_manifest.csv` | 改變測試集合，需保留所需欄位。 |
| `--output_dir` | `hallucination_results/` | 結果根目錄。 |
| `--tag` | `baseline` | 輸出子目錄，同名結果可能被覆寫。 |
| `--limit` | 不限制 | 只處理清單前 N 筆，不是隨機抽樣。 |

Manifest 前段可能集中於某些噪音條件，limit 適合除錯，不宜直接推論全集效果。

```bash
python -u scripts/run_hallucination_test.py \
  --gpu 0 \
  --limit 20 \
  --output_dir outputs/hallucination_review \
  --tag baseline_first20
```

程式內設定：

- `RATIO_THRESHOLD = 2.0`：輸出字數／GT 字數超過 2.0，判為長輸出。
- `SR = 16000`：16 kHz 音訊。
- `num_beams=1`、`do_sample=False`：逐筆 greedy generation。
- 固定中文與 transcribe decoder prompt。

這支程式沒有 `--heads`。載入微調 checkpoint 與執行 head mask 是不同操作。

---

## 6. `calculate_mer.py`

讀取既有轉錄與 reference，進行正規化及 MER 計算，不重新執行模型。

| 參數 | 預設值 | 用途與調整影響 |
|---|---|---|
| `--sets` | `test1 test2 test3 test4 1hour` | 指定評估集合，可選一個或多個。 |
| `--tag` | `baseline` | 讀取 `input_dir/tag/`，輸出至 `output_dir/<tag>_mer/`。 |
| `--input_dir` | `inference_results/` | 原始轉錄根目錄，不是單一 raw.txt 路徑。 |
| `--output_dir` | `mer_results/` | MER 結果根目錄。 |

接續第 4 節：

```bash
python scripts/calculate_mer.py \
  --sets test1 \
  --tag param_review_head_06 \
  --input_dir outputs/head_review \
  --output_dir outputs/mer_review
```

### 程式內設定

| 設定 | 目前內容 | 調整影響 |
|---|---|---|
| `REF_MAP` | Test3 用 Test1 reference；Test4 用 Test2 reference | 改變配對的正確答案。 |
| `MER_DIR` | `general_testsets/refs/` | 沒有 CLI 選項；改 input dir 不會同步改 reference 位置。 |
| `OpenCC("s2t")` | 簡轉繁 | 改變評估正規化口徑。 |
| `synonym_groups` | 數字、字形與部分符號對應 | 影響哪些內容視為等價，不是改善模型。 |
| `mer <= 0.9` | 保留於過濾後統計的條件 | 影響 filtered MER、D/S/I rate、錯誤對統計與高 MER 清單。 |

特別注意：這支程式輸出的 Del、Sub、Ins rate，使用的是 **MER ≤ 0.9 的過濾後樣本**。

因此修改 0.9 不只改變 `MER_flt`，也會改變上述錯誤統計；未過濾的 `MER` 不受這個門檻影響。若修改門檻，也要同步更新報告中寫死的「0.9」文字。

這與三指標 summary 的彙總方式不同，不宜直接將兩種表格的 D/S/I rate 視為相同口徑。

---

## 7. `audit_baseline_repro.py`

比較重新推論與原始 manifest baseline 的字數、比例及分類。

| 參數 | 預設值 | 用途與調整影響 |
|---|---|---|
| `--detail` | 必填 | 幻覺測試 detail，需保留原 baseline 欄位。 |
| `--output_dir` | 必填 | 稽核輸出位置。 |

```bash
python scripts/audit_baseline_repro.py \
  --detail hallucination_results/baseline_repro_full_20260824/hallucination_detail.csv \
  --output_dir outputs/baseline_audit_review
```

程式內設定：

| 設定 | 目前值 | 影響 |
|---|---:|---|
| 長輸出比例門檻 | `2.0` | 稽核中的原始與目前長輸出分類。 |
| 字數容許差異 | `0.05` | 「字數落在原始值 ±5%」統計。 |
| 最大字數差異清單 | `100` 筆 | 只改變報告列數。 |

放寬容許差異會讓稽核條件較容易通過，不代表生成內容更接近。

稽核依 CSV 內的比例與字數計算，不重新生成；若比例欄位有四捨五入，接近分類邊界時也應回頭核對原始字數。字數相同不代表文字逐字相同。

---

## 8. `run_cag_lite.py`

比較相同 decoder token history 下，原始與反事實音訊的 token 分布，計算 KL、JS、target log-probability drop、top-1 agreement。

### 模型與資料

| 參數 | 預設值 | 用途 |
|---|---|---|
| `--gpu` | `0` | 執行 GPU。 |
| `--model` | `openai/whisper-small` | 模型名稱或本機路徑。 |
| `--revision` | 不指定 | 重現時建議明確固定 commit。 |
| `--dataset` | `hallucination` | 可選 hallucination、test1、test2、test3、test4、1hour。 |
| `--manifest` | `manifests/hallucination_testset_manifest.csv` | 用於 hallucination；一般集由目錄與 reference 蒐集。 |
| `--output_dir` | `cag_results/` | 輸出根目錄。 |
| `--tag` | 必填 | 實驗子目錄。 |

### 選樣、分片與紀錄

| 參數 | 預設值 | 用途與調整影響 |
|---|---|---|
| `--sample_size` | 不限制 | 依 seed 隨機抽 N 筆，最多為全集大小。 |
| `--seed` | `20260824` | 同時影響抽樣與 noise 分支亂數。 |
| `--offset` | `0` | 略過選樣後前 N 筆。 |
| `--limit` | 不限制 | 保留 offset 後前 N 筆。 |
| `--num_shards` | `1` | 最終選定資料分成幾片。 |
| `--shard_id` | `0` | 目前執行哪一片，從 0 開始。 |
| `--resume` | 關閉 | 依既有 sample key 跳過已處理樣本。 |
| `--retry_errors` | 關閉 | 搭配 resume，重新處理先前只有錯誤紀錄的樣本。 |
| `--save_token_details` | 關閉 | 額外保存 token 層級 JSONL，增加輸出量。 |

實際順序：

```text
隨機抽樣 → 按 sample key 排序 → offset → limit → 分片
```

未指定 sample size 時，不做前兩項抽樣與排序。

`--limit 100 --num_shards 2` 是先取 100 筆，再分成每片約 50 筆。

Offset 建議使用非負整數，limit 與 sample size 使用正整數。不要依賴負數切片的程式行為作為正式選樣方式。

### 續跑時的檢查

程式會比對 metadata 的：

```text
model、revision、dataset、seed、perturbations、
shift_seconds、noise_snr_db、attention_mask_mode、
num_shards、shard_id
```

其中任一不一致會停止。

但它沒有完整驗證 manifest 內容、sample size、limit、offset 或輸入檔案是否被修改，因此續跑仍應保持資料及選樣條件一致。

Retry 採追加寫入，不會刪掉舊錯誤列。同一 sample key 可能同時保留舊錯誤與新成功紀錄；summary 的 errors 也可能仍計入舊錯誤列，不能直接當作重試後仍失敗的唯一樣本數。

中途才開啟 save token details，也不會補回已跳過樣本的 token 明細。

### 擾動與 mask

| 參數 | 預設值 | 用途與調整影響 |
|---|---|---|
| `--perturbations` | `silence shift noise` | 選擇反事實分支。減少分支可降低計算量，但會改變綜合指標。 |
| `--shift_seconds` | `1.0` | 右移秒數，前端補零、尾端裁掉；不小於音訊長度時變成全零。 |
| `--noise_snr_db` | `0.0` | Gaussian noise SNR；降低代表噪音更強。 |
| `--attention_mask_mode` | `legacy` | legacy 不明確傳入 audio mask；mask 則傳入 generate 與 forward。 |

Noise 分支最後會將振幅裁切至 −1 到 1，強噪音時實際波形不完全等同理想線性 SNR。

綜合 CAG 指標取已選分支的平均；只跑 silence 與跑三分支，不能直接當成同一個綜合分數比較。後續 gate 需要 noise JS 時，也必須保留 noise 分支。

```bash
python -u scripts/run_cag_lite.py \
  --gpu 0 \
  --model openai/whisper-small \
  --revision 973afd24965f72e36ca33b3055d56a652f456b4d \
  --dataset hallucination \
  --sample_size 20 \
  --seed 20260824 \
  --perturbations silence shift noise \
  --shift_seconds 1 \
  --noise_snr_db 0 \
  --attention_mask_mode mask \
  --output_dir outputs/cag_review \
  --tag mask_snr0
```

比較 SNR 時，固定樣本與其他設定，再以 SNR 10 執行並更換 tag。

---

## 9. `run_cag_lite_before_attention_mask_20260825.py`

加入 audio attention mask 選項前的歷史版本。

支援第 8 節其餘全部參數，預設值相同，但沒有 `--attention_mask_mode`。

其續跑 metadata 檢查與新版類似，但不含 attention mask mode。選樣順序、分片與追加錯誤紀錄的注意事項相同。

主要用於對照早期流程。新實驗建議使用 `run_cag_lite.py`；要對照舊行為時，可先使用 legacy mode，再確認與目標歷史結果是否一致。

```bash
python -u scripts/run_cag_lite_before_attention_mask_20260825.py \
  --gpu 0 \
  --dataset hallucination \
  --sample_size 5 \
  --seed 20260824 \
  --perturbations silence shift noise \
  --output_dir outputs/cag_review \
  --tag historical_sample5
```

---

## 10. `run_cag_suppression.py`

讀取既有 CAG 指標，只有通過 gate 的樣本重新解碼，其他樣本沿用來源 baseline。

### 模型、資料與選樣

| 參數 | 預設值 | 用途 |
|---|---|---|
| `--gpu` | `0` | 使用的 GPU。 |
| `--model` | `openai/whisper-small` | 重新解碼模型，應與來源條件配合。 |
| `--revision` | 不指定 | 建議固定與來源一致的版本。 |
| `--detail_csv` | 必填 | 含 CAG 特徵的 detail。 |
| `--tag` | 必填 | 新實驗名稱，目錄已存在會停止。 |
| `--output_dir` | `suppression_results/` | 結果根目錄。 |
| `--label` | `all` | 可選 all、hallucination、normal。 |
| `--selection` | `random` | 可選 random、highest_ratio、highest_risk。 |
| `--sample_size` | 不限制 | 選定順序的前 N 筆。 |
| `--seed` | `20260908` | Random 選樣順序。 |

選樣前略過來源 error。Label 依來源 `current_is_hallucination`，不是本次重新分類。

`highest_risk` 不是加權風險分數：先按 top-1 agreement 由高至低，平手時再按 noise JS 由低至高排序。

### Gate

| 參數 | 預設值 | 調整影響 |
|---|---:|---|
| `--top1_threshold` | `0.7108843537414966` | Top-1 agreement 必須 ≥ 此值；降低會放寬。 |
| `--noise_js_threshold` | `0.05600888452620991` | Noise JS 必須 ≤ 此值；提高會放寬。 |

兩項必須同時成立。任一數值缺失或無效時不通過。

Gate 放寬可能增加重新解碼量，也增加正常輸出被改動的機會。這裡使用的綜合 top-1 agreement，也會受到來源 CAG perturbations 組成影響。

### 程式內解碼設定

| Variant | 設定 |
|---|---|
| `baseline` | 沿用來源文字 |
| `no_repeat_3` | `no_repeat_ngram_size=3` |
| `rep_penalty_115` | `repetition_penalty=1.15` |
| `combined` | 同時使用上述設定 |

設定在 `VARIANTS`，不能直接透過同名 CLI 修改。

```bash
python -u scripts/run_cag_suppression.py \
  --gpu 0 \
  --revision 973afd24965f72e36ca33b3055d56a652f456b4d \
  --detail_csv cag_results/cag_attention_mask_test3_full/cag_detail.csv \
  --sample_size 20 \
  --top1_threshold 0.7108843537414966 \
  --noise_js_threshold 0.05600888452620991 \
  --output_dir outputs/suppression_review \
  --tag constrained_default_gate
```

---

## 11. `run_cag_contrastive.py`

在 CAG gate 上，加入原始與反事實音訊的對比解碼。

支援第 10 節全部 12 個 CLI 參數，預設值相同，另外提供：

| 參數 | 預設值 | 用途與調整影響 |
|---|---:|---|
| `--alpha` | `0.3` | 非負的對比修正強度。提高會放大差異，也可能改變正常用詞。 |
| `--candidate_topk` | `10` | 只保留目前 scores 最高的 K 個候選；需正整數。加大提供更多重新選詞空間。 |
| `--contrast_cap` | `5.0` | 對比分數裁切至 ±cap。提高允許更強修正；應使用非負值，現有程式未完整驗證。 |
| `--shift_seconds` | `1.0` | Shift 右移秒數，補零並裁切尾端。 |
| `--noise_snr_db` | `0.0` | Noise SNR，降低代表更強噪音。 |
| `--max_new_tokens` | `440` | 通過 gate 後重新生成的新增 token 上限。降低會限制長度，也可能截掉正確內容。 |

固定比較：

```text
baseline
constrained
cf_silence
cf_shift
cf_noise
cf_all
```

重要行為：

- 所有重新解碼 variants 固定使用 no-repeat trigram 與 repetition penalty 1.15。
- `alpha=0` 只移除對比修正，限制解碼仍存在，不是恢復來源 baseline。
- `candidate_topk=1` 時幾乎沒有重新選詞空間。
- `cf_all` 等權平均三個分支的 log-probability，沒有分支權重 CLI。
- `max_new_tokens` 不會限制來源 baseline 或未通過 gate、直接沿用的文字。
- Token 上限仍受模型序列長度限制，不能無限制提高。
- Seed 同時影響 random 選樣與反事實 noise。
- Noise 生成與波形處理不同於 CAG-lite；相同 seed、SNR 不代表相同波形。

```bash
python -u scripts/run_cag_contrastive.py \
  --gpu 0 \
  --revision 973afd24965f72e36ca33b3055d56a652f456b4d \
  --detail_csv cag_results/cag_attention_mask_test3_full/cag_detail.csv \
  --sample_size 20 \
  --seed 20260908 \
  --alpha 0.3 \
  --candidate_topk 10 \
  --contrast_cap 5 \
  --shift_seconds 1 \
  --noise_snr_db 0 \
  --max_new_tokens 440 \
  --output_dir outputs/contrastive_review \
  --tag alpha03_top10
```

Alpha 可分別測試 0、0.1、0.3、0.5，其他條件固定並更換 tag。這些是比較設定，不代表已確認的最佳值。

---

## 12. `run_three_metric_grounding.py`

擷取單一樣本的三指標、token 機率、attention 與對齊資料。

| 參數 | 預設值 | 用途與調整影響 |
|---|---|---|
| `--gpu` | `"0"` | GPU 編號，以字串接收。 |
| `--model` | `openai/whisper-small` | 分析模型。 |
| `--revision` | 固定 revision，見第 1 節 | 應與來源結果一致。 |
| `--detail_csv` | `cag_results/cag_attention_mask_test3_full/cag_detail.csv` | 查找樣本及來源輸出。 |
| `--stem` | 必填 | 需恰好對應一筆有效資料。 |
| `--output_dir` | `token_grounding_results` | 輸出根目錄。 |
| `--tag` | 必填 | 輸出子目錄，重複使用可能覆寫檔案。 |
| `--median_width` | `7` | DTW 前的時間軸中值濾波寬度，以 encoder frames 計。大於 1 時需為奇數；建議以 1 關閉濾波。 |

加大 median width 會平滑短暫尖峰，也可能抹去細節。它影響用於 DTW 的平滑 attention，不直接改變由原始 attention 計算的峰值、預期時間與 alignment confidence。

### 程式內設定

| 設定 | 值 | 影響 |
|---|---:|---|
| `duration_window_size` | `8` | CSV 中 duration 欄位的窗口，沒有 window size CLI。 |
| `alignment_radius_frames` | `2` | 峰值前後各取 2 frames。擴大半徑會使累計質量不減，原門檻需重新校準。 |
| Frame 時間換算 | `0.02` 秒 | 對應目前 encoder frame，不是一般調參項目。 |

Evidence Stop 會從逐 token 欄位重組指定 W，因此 CSV 內 duration 使用 W=8，不代表停止程式只能使用 W=8。

```bash
python -u scripts/run_three_metric_grounding.py \
  --gpu 0 \
  --detail_csv cag_results/cag_attention_mask_test3_full/cag_detail.csv \
  --stem common_voice_zh-TW_17370450_260 \
  --median_width 7 \
  --output_dir outputs/grounding_review \
  --tag three_metric_case01
```

---

## 13. `run_token_grounding.py`

早期 grounding 程式，保存 token 機率、attention entropy、max attention、預期時間與 DTW。

支援第 12 節相同的 8 個 CLI 選項與預設值：

```text
--gpu
--model
--revision
--detail_csv
--stem
--output_dir
--tag
--median_width
```

Median width 的行為相同，但沒有新版三指標擷取程式的完整新增欄位。建立三指標 calibration 應使用 `run_three_metric_grounding.py`。

```bash
python -u scripts/run_token_grounding.py \
  --gpu 0 \
  --stem common_voice_zh-TW_17370450_260 \
  --median_width 1 \
  --output_dir outputs/grounding_review \
  --tag legacy_case01_no_filter
```

---

## 14. `summarize_token_grounding.py`

彙整既有 clean/noisy 配對 grounding，不重新執行模型。

| 參數 | 預設值 | 用途 |
|---|---|---|
| `--root` | `token_grounding_results/paired12` | 需含 `test1_clean/<stem>/` 與 `test3_hall/<stem>/`。 |
| `--output_dir` | `token_grounding_results/paired12/analysis` | 表格、報告與圖表輸出位置。 |

### 程式內分析設定

| 設定 | 目前值 | 調整影響 |
|---|---|---|
| 尾端範圍 | 最後最多 30 tokens | 改變 tail 指標的觀察區間。 |
| `maximum_width` | 40 | 描述性重複片語搜尋上限。 |
| 最少重複次數 | 單 token 8 次、雙 token 5 次、其餘 3 次 | 降低較容易找到重複，也較容易涵蓋正常重複。 |
| 最少覆蓋長度 | 8 tokens | 重複片段最少長度。 |
| 重複區段觀察長度 | `max(12, width × 3)` | 決定該區段 attention 統計範圍。 |
| Attention stall | Peak span ≤ 0.50 秒，且 expected span ≤ 1.00 秒 | 放寬較容易被描述為停滯。 |
| 時間倒退 | 相鄰 expected time 差 < −0.20 秒 | 門檻越接近 0，越容易計入較小倒退。 |
| 配對數 | 恰好 12 組 | 改 root 不會自動適應其他樣本數，需修改檢查與報告文字。 |

這些是描述性分析規則，不是 Evidence Stop 的正式 loop 條件。

```bash
python scripts/summarize_token_grounding.py \
  --root token_grounding_results/paired12 \
  --output_dir outputs/paired_grounding_review
```

---

## 15. `analyze_hallucination_onsets.py`

依 reference-guided onset 分析幻覺前後訊號。

| 參數 | 預設值 | 用途與調整影響 |
|---|---|---|
| `--paired_root` | `token_grounding_results/paired12` | 配對資料根目錄。 |
| `--labels` | `token_grounding_results/paired12/analysis/hallucination_onset_labels.csv` | Onset 標註，更改起點會改變區段統計。 |
| `--test3_detail` | `cag_results/cag_attention_mask_test3_full/cag_detail.csv` | Reference 與來源資料。 |
| `--output_dir` | `token_grounding_results/paired12/onset_analysis` | 輸出位置。 |
| `--model` | `openai/whisper-small` | 載入 processor/tokenizer 解碼既有 token，不重新進行聲學推論。 |
| `--revision` | 固定 revision，見第 1 節 | 應與既有 token 的來源版本一致。 |

標註資料的重要欄位：

- `hallucination_onset_token`：幻覺起點，內容 token 的 0-based index。
- `repeat_onset_token`：重複起點，可能與幻覺起點不同。
- `last_supported_token`：最後受支持 token 的紀錄。
- `confidence`、`annotation_basis`、`note`：判斷依據。

這些是資料欄位，不是同名 CLI。

目前要求恰好 12 筆 labels，onset 必須在對應 token 範圍內；另以 −0.20 秒作為時間倒退分析條件。修改標註應保留判斷依據，不應只為改善圖表或數字移動起點。

```bash
python scripts/analyze_hallucination_onsets.py \
  --paired_root token_grounding_results/paired12 \
  --labels token_grounding_results/paired12/analysis/hallucination_onset_labels.csv \
  --test3_detail cag_results/cag_attention_mask_test3_full/cag_detail.csv \
  --output_dir outputs/onset_review
```

---

## 16. `analyze_cag_lite.py`

分析既有 CAG 特徵分布、AUROC、AUPRC 與探索性最佳 F1。

| 參數 | 預設值 | 用途 |
|---|---|---|
| `--positive` | 必填 | 第一份 detail，通常為幻覺條件集。 |
| `--control` | 必填 | 第二份 detail，通常為一般控制組。 |
| `--output_dir` | 必填 | 分析輸出位置。 |
| `--label_column` | `analysis_label` | 實際分類欄位，請使用 0/1。 |

程式不會因檔案傳入 positive 就自動標為 1；兩份 CSV 都依 label column 分類。

`METRICS` 固定風險方向：

- KL、JS、target log-probability drop：低值視為高風險。
- Top-1 agreement：高值視為高風險。

方向修改會改變 AUROC 與門檻解讀，不宜只為提高結果而事後反轉。

程式搜尋的是本批資料上的最佳 F1，沒有 `--threshold` 選項。輸出的 `risk_threshold` 是風險分數門檻：低值高風險的特徵會先取負值，因此不能直接將它當作原始特徵的同方向門檻。

這些門檻仍需獨立資料驗證。

```bash
python scripts/analyze_cag_lite.py \
  --positive cag_results/cag_attention_mask_hallucination_p300/cag_detail.csv \
  --control cag_results/cag_attention_mask_test1_full/cag_detail.csv \
  --label_column analysis_label \
  --output_dir outputs/cag_analysis_review
```

---

## 17. `compare_attention_mask_ablation.py`

依 sample key 配對 legacy 與 mask 結果，不重新執行模型。

| 參數 | 預設值 | 用途與調整影響 |
|---|---|---|
| `--legacy` | 必填 | 未明確傳入 audio attention mask 的 detail。 |
| `--mask` | 必填 | 明確傳入 mask 的 detail。 |
| `--output_dir` | 必填 | 比較輸出位置。 |
| `--top_k` | `30` | 最大 CAG KL 絕對差異清單的列數，不影響整體比較統計。 |

程式使用共同有效 sample key 配對，不依 CSV 行號。每份資料中若有重複的有效 sample key，會停止。

Top-k 清單按 `abs(mask_cag_kl − legacy_cag_kl)` 排序，不是任意特徵的最大差異。若有可列出的樣本，即使 top_k 設為 0 或負數，程式仍至少列一筆；建議使用正整數。

此參數與對比解碼的 candidate top-k 無關。

```bash
python scripts/compare_attention_mask_ablation.py \
  --legacy cag_results/cag_attention_legacy_test1_full/cag_detail.csv \
  --mask cag_results/cag_attention_mask_test1_full/cag_detail.csv \
  --top_k 10 \
  --output_dir outputs/attention_mask_review
```

---

## 跨程式固定設定

| 設定 | 目前行為 | 調整注意事項 |
|---|---|---|
| `RATIO_THRESHOLD` | 多支程式使用 2.0 | 改變的是長輸出判定口徑，應同步核對推論、分析、稽核與報告。 |
| `SR` | 16,000 Hz | 對應 Whisper 前處理，不能只改常數而不確認 processor 與時間換算。 |
| 語言／任務 prompt | 中文、transcribe | 沒有統一 language CLI，需修改相關生成程式。 |
| `num_beams=1` | 多數使用 greedy decoding | 修改會改變 baseline、token history 與後續分析。 |
| `do_sample=False` | 不採抽樣生成 | 改為抽樣後，需另外處理生成亂數與參數，原 seed 未必涵蓋。 |
| Alignment heads | 優先使用模型 generation config | 沒有有效設定時，grounding／evidence 程式使用後半 decoder layers 的 heads 平均。變更會影響指標與校準。 |
| 數值精度 | 多數 GPU 用 float16、CPU 用 float32 | 影響資源與數值；一般測試集推論程式目前固定 float16。 |
| 圖表尺寸／DPI | 各繪圖函式內設定 | 主要影響清晰度與檔案大小，不改變已計算的數值。 |

本目錄沒有 Head6 微調訓練入口。不能在既有評估程式上加入 learning rate、batch size 等未支援參數，就開始微調。

## 結果與輸出的使用原則

- 改指標定義、alignment 半徑或 heads 時，應重新產生相容的 calibration，不能只修改停止端。
- 改長輸出比例門檻或 MER 正規化時，應將結果視為不同評估口徑。
- 更換模型或 checkpoint 時，應同時檢查 processor、tokenizer 與 revision。
- Head 遮罩、audio attention mask、CAG gate 是不同機制。
- 分析程式多半會覆寫同名報告，請使用新的 output dir。
- 有 errors 或重試紀錄時，先核對有效樣本與唯一 sample key，再解讀摘要。
- 沒有有效 reference 的 MER 不應解讀為零辨識錯誤。

每次比較至少保留：

```text
程式名稱與 Git commit
模型及 revision
完整執行指令
輸入清單與有效樣本數
seed、窗口、門檻、擾動與解碼設定
detail、summary、metadata
錯誤及重試處理方式
```

不是每支程式都會自動保存上述全部內容。尤其程式內常數與分析設定，調整後應另外記錄。

正式判斷效果時，請同時檢查長輸出、MER、插入、刪除、空輸出與正常輸出改動，不只看單一指標。