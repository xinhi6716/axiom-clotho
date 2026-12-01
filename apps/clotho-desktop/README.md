# Axiom Clotho｜RRAM 互動實驗桌面

## 開啟

**[下載 Windows 免安裝 ZIP](downloads/Clotho_Interactive_Windows.zip)**，內含四組 CSV 範例。

Windows 將 ZIP **完整解壓**後，雙擊 `START_Clotho.cmd`。如果有 Edge，開成獨立視窗；如果不能用啟動器，雙擊同資料夾的 `index.html`。其他系統可用現代瀏覽器開啟 `index.html`。不用裝 Python、不用登入、不用上網。保留相鄰的三個 JS 檔案。

## 學弟妹演示：三分鐘

1. 打開程式預設就是 **① 觸界**。切兩條同配方、不同脈衝順序的序列，解釋「兩個等量反向脈衝，碰到邊界後竟然抵銷不了」。看上方兩種模型的留出 MAE。
2. 切到 **② 邊界設錯**，讓大家看誤差排名反轉；再切 **③ 不觸界**，看兩模型持平。
3. 現場從 `samples` 開啟 `04_predict_no_truth.csv`。任選一條序列，匯出全部預測；沒有提供測試電流仍會預測，但不會顯示 MAE。也可以修改一個訓練電流後重匯入，觀察預測值改變。

| 可直接匯入的資料 | 內容 |
| --- | --- |
| `01_rail_active.csv` | 有限狀態觸界 |
| `02_wide_rail.csv` | 生成機制沒有設這組邊界 |
| `03_interior.csv` | 小脈衝、不觸界 |
| `04_predict_no_truth.csv` | 同一觸界案例，移除全部測試真值 |

四組皆是合成資料，由倉庫的 [RRAM state-prior stress replay](../../tools/replay_rram_state_prior_stress.py) 的生成規則匯出，不含量測或私人資料。每組 20 條訓練序列、8 條留出測試序列。這是可以重新訓練和做推論的教學用模型，尚未執行 TabPFN 對照，也沒有估計 SET/RESET 或做完整元件物理驗證。

## 自備 CSV

UTF-8 逗號分隔，第一行：

```csv
split,recipe,device,step,voltage,pulse_1,pulse_2,current
```

- `split` 是 `train` 或 `test`；配方和序列不得跨切分。 `recipe` 是一個數值製程描述量；細節可先照範例格式。
- `device` 是一條序列的唯一 ID；相同 ID 的配方與兩個脈衝須一致。 `step` 從 0 開始、不可重複或跳號，以它決定曲線連線方向。
- `voltage` 用 V；兩個 `pulse` 是無因次狀態增量，不是以 V 填入的脈衝振幅。所有 `current` 用同一個單位。訓練電流必填，測試電流可留空。空值不當成 0。
- 至少兩個不同訓練配方，且須有足夠不同的脈衝歷程以辨識四個係數。最多 20,000 筆／5 MB。不接收欄位內有逗號或換行的 Excel 自訂文字。
- 模型以初始狀態 0.5 加上兩個脈衝；有界版每步限制在 [0,1]。兩組用相同四項特徵結構、各自只用 train 做最小平方法；同一測試資料並行預測。留出 MAE 只用有真值的點，由點、序列、配方逐層等權彙總，畫面會列出涵蓋量。

有 Node.js 的開發者可執行 `node apps/clotho-desktop/test_model.cjs` 重跑四份資料、驗證重新擬合與測試標籤隔離。
