# CSV reanalysis / 統計重算說明

輸入：formal_results.csv（700 rows；680 generation attempts + 20 human references）。
分析範圍：驗證 CSV 內部統計，不代表 MIDI 或推論獨立重現。

## 方法
- D：六個 marginal 1D Wasserstein distances 各除以原始 20 個 reference 的 sample SD，再平均。
- D 的 95% 區間：1000 次 song-cluster percentile bootstrap，seed 2026。每次同步重抽 20 個 song clusters，保留其所有 seeds 與對應 reference；固定原始 reference SD。因此區間條件於此標準化尺度，沒有涵蓋 SD 估計的不確定性。
- D 差值：使用相同 bootstrap song draws，相減後取 percentile 區間。
- 配對特徵：先保留 A、B 都 valid 的 song/seed 配對，先算同曲平均差，再等權平均曲目；5000 次 song bootstrap。這與兩組各自有效樣本的 pooled means 差值不相同。
- 未作多重比較校正；屬探索性分析，非預註冊確認性檢定。
- 零事件組的 empirical cluster bootstrap 會退化為 [0,0]，不代表真實風險為零；勿把該區間當作可靠度保證。

## 核心結果
- T1.2_p0.95 D=0.477407，95% cluster percentile interval [0.408971,0.799898]。
- T1.0_p1.00 D=0.418023，區間 [0.381437,0.692102]。
- 前者減後者 D 差值 0.059384，區間 [-0.107884,0.283164]。目前無法據此區分兩者距離表現。
- T1.5 下 p1.00 減 p0.95 的 D 差值 0.684141，區間 [0.460930,0.935046]。
- 同一高溫比較的配對 pitch-range 差 17.85 semitones，區間 [11.582917,24.433750]。
- rp1.05 減 baseline（T=.6,p=.95），配對 valid-only scale coverage 差 -0.265689，區間 [-0.299743,-0.222429]；52 valid matched pairs，19 songs。
- rp1.10 與 rp1.20 的 60 組配對 failure flags 全部相同；40 組皆有效中，31 組六項描述特徵完全相同。需要 token/MIDI hash 和 decoder traces 查核；特徵相同不能證明音樂相同。
- 拿掉六項特徵中的任一項，conditional D 最低者仍為 T1.0_p1.00；這不包含 failure 成本。

## 檔案
recomputed_summary_cluster_CI.csv：完整重算均值、SD、D、區間、有效與超限數。
wasserstein_components.csv：每特徵標準化距離。
leave_one_metric_out.csv：拿掉任一特徵的全部排名。
paired_contrasts.csv：指定比較的 D 與配對特徵差。
audit_metadata.json：稽核摘要與分析參數。
reanalysis.py：本次計算程式，需 numpy/pandas/scipy；在含 formal_results.csv 的目錄執行。

## 限制
輸入指標本身已四捨五入；本次直接分析既有數值，未修正指標實作。超限仍只是 note-budget exceedance；不能單憑 CSV 證實 time freeze。未完成新的模型實驗或修訂 PDF 編譯。
