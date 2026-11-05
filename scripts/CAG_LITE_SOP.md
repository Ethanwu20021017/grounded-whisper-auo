# Grounded-Whisper：Baseline 重現與 CAG-lite 兩日雛形 SOP

本 SOP 不修改學長交接的三支原始程式。`run_cag_lite.py` 與
`analyze_cag_lite.py` 請放入 `audio_package/scripts/`。

## 0. 先確認資料包位置與數量

從 `audio_package/` 根目錄執行：

```bash
pwd
find hallucination_testset -type f -name '*.wav' | wc -l
find general_testsets/test1 -maxdepth 1 -type f -name '*.wav' | wc -l
wc -l manifests/hallucination_testset_manifest.csv
```

預期：幻覺音檔 2,206、test1 音檔 252、manifest 2,207 行（含表頭）。

## 1. 鎖定執行環境

不要在第一輪實驗前升級套件。先把版本保存：

```bash
mkdir -p experiment_logs
python - <<'PY' | tee experiment_logs/environment_20260824.txt
import sys
import torch, torchaudio, transformers, jiwer, opencc
print('python      ', sys.version)
print('torch       ', torch.__version__)
print('torchaudio  ', torchaudio.__version__)
print('transformers', transformers.__version__)
print('jiwer       ', getattr(jiwer, '__version__', 'unknown'))
print('cuda        ', torch.version.cuda)
print('gpu         ', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
PY
```

## 2. Baseline smoke test

先只跑 20 筆，確認模型可載入、音檔路徑正確、沒有 error：

```bash
python -u scripts/run_hallucination_test.py \
  --gpu 0 \
  --model openai/whisper-small \
  --tag baseline_repro_smoke20 \
  --limit 20 2>&1 | tee experiment_logs/baseline_repro_smoke20.log
```

檢查：

```bash
wc -l hallucination_results/baseline_repro_smoke20/hallucination_detail.csv
head -2 hallucination_results/baseline_repro_smoke20/hallucination_summary.csv
```

CSV 應為 21 行。接著確認 `error` 欄全部空白。不要用這 20 筆的幻覺率下研究結論，
因為 manifest 前段集中在 `n300_white` 條件。

## 3. 完整重現幻覺 baseline

```bash
python -u scripts/run_hallucination_test.py \
  --gpu 0 \
  --model openai/whisper-small \
  --tag baseline_repro_20260824 \
  2>&1 | tee experiment_logs/baseline_repro_20260824.log
```

完成後驗收：

```bash
wc -l hallucination_results/baseline_repro_20260824/hallucination_detail.csv
cat hallucination_results/baseline_repro_20260824/hallucination_summary.csv
```

detail 應為 2,207 行。`baseline_manifest_reference` 的 100% 是原始篩選結果；重新推論
不一定仍為 100%，因為模型 revision、Transformers 版本或解碼環境可能不同。

接著執行重現稽核：

```bash
python scripts/audit_baseline_repro.py \
  --detail hallucination_results/baseline_repro_20260824/hallucination_detail.csv \
  --output_dir hallucination_results/baseline_repro_20260824/audit

cat hallucination_results/baseline_repro_20260824/audit/baseline_reproduction_audit.txt
```

Manifest 沒有保存原始 baseline 的完整輸出文字，因此目前能驗證的是 hallucination label
與 output character count，而不是逐字轉錄完全一致。

重要：原始 baseline 腳本會把推論 error 產生的空字串算成非幻覺。正式抄錄結果前，
一定要先確認 detail CSV 的 `error` 欄沒有內容。

## 4. 重現一般語音 test1 baseline

```bash
python -u scripts/run_inference_testsets.py \
  --gpu 0 \
  --model openai/whisper-small \
  --tag_prefix repro_20260824_ \
  --sets test1 \
  2>&1 | tee experiment_logs/test1_repro_20260824.log

python scripts/calculate_mer.py \
  --tag repro_20260824_baseline \
  --sets test1 \
  2>&1 | tee experiment_logs/test1_mer_repro_20260824.log
```

驗收：配對筆數應為 252，並保存 `mer_results/repro_20260824_baseline_mer/summary.txt`。

## 5. CAG-lite smoke test

每筆 CAG 包含一次正常 generate，以及原始、silence、shift、noise 四次
teacher-forced forward。先跑兩筆：

```bash
python -u scripts/run_cag_lite.py \
  --gpu 0 \
  --model openai/whisper-small \
  --dataset hallucination \
  --tag cag_smoke2 \
  --limit 2 \
  --perturbations silence shift noise \
  2>&1 | tee experiment_logs/cag_smoke2.log
```

檢查：

```bash
cat cag_results/cag_smoke2/cag_summary.csv
python - <<'PY'
import csv
p='cag_results/cag_smoke2/cag_detail.csv'
rows=list(csv.DictReader(open(p, encoding='utf-8')))
print('rows =', len(rows))
for r in rows:
    print(r['package_file'], 'error=', r['error'], 'CAG-KL=', r['cag_kl_mean'])
PY
```

兩筆都應有非空的 `cag_kl_mean`、`cag_js_mean`，且 `error` 為空。

## 6. 跑 300 筆幻覺條件

`--sample_size` 使用固定 seed 隨機抽樣，不會只取 manifest 前 300 筆：

```bash
python -u scripts/run_cag_lite.py \
  --gpu 0 \
  --model openai/whisper-small \
  --dataset hallucination \
  --tag cag_hallucination_p300 \
  --sample_size 300 \
  --seed 20260824 \
  --perturbations silence shift noise \
  --resume \
  2>&1 | tee experiment_logs/cag_hallucination_p300.log
```

若 SSH 中斷，執行完全相同的指令即可從 detail CSV 續跑。

## 7. 跑正常語音控制組 test1

```bash
python -u scripts/run_cag_lite.py \
  --gpu 0 \
  --model openai/whisper-small \
  --dataset test1 \
  --tag cag_control_test1 \
  --perturbations silence shift noise \
  --resume \
  2>&1 | tee experiment_logs/cag_control_test1.log
```

預期產生 252 筆 control。一般測試集不等於人工確認的 hallucination-negative；目前僅作
探索性正常控制組。

## 8. 比較 hallucination 與 control

```bash
python scripts/analyze_cag_lite.py \
  --positive cag_results/cag_hallucination_p300/cag_detail.csv \
  --control cag_results/cag_control_test1/cag_detail.csv \
  --output_dir cag_results/cag_prototype_comparison
```

主要輸出：

- `cag_detection_metrics.csv`：每個 CAG 特徵的 AUROC、AUPRC、探索性最佳 F1。
- `cag_comparison_boxplots.png`：控制組與幻覺條件的分布比較。
- `comparison_summary.txt`：可直接整理進簡報的總覽。

計畫假說預期 hallucination 的 KL、JS 與 target log-probability drop 較低，而
top-1 agreement 較高。AUROC 接近 0.5 表示該 feature 尚無分離力；低於 0.5 時先檢查
perturbation 強度、資料標記與分組，不要直接反轉結論。

## 9. 後天雛形的最低驗收標準

1. 完整 baseline detail 有 2,206 筆且 error 為 0。
2. test1 MER 成功配對 252 筆。
3. CAG hallucination 至少 300 筆、control 至少 252 筆，error 為 0。
4. 三種 perturbation 都有 KL、JS、target log-probability drop 與 top-1 agreement。
5. 簡報只把 AUROC/F1 稱為「探索性結果」，不宣稱已完成正式 detector。
