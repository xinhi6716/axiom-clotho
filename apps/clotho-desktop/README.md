# Axiom Clotho｜CSV 3D 工作台

**[下載 Windows 免安裝 ZIP](downloads/Clotho_Interactive_Windows.zip)**。Windows 將 ZIP **完整解壓**後，雙擊 `START_Clotho.cmd`（使用 Windows 的 HTML 檔案關聯），或用 Edge / Chrome 開啟同資料夾的 `index.html`。macOS / Linux 也可直接開啟 `index.html`。不要只複製單一 HTML 檔，請保留相鄰檔案。

三組可直接匯入工作台的合成範例在 `samples/`：`3d_sensor_demo.csv`（多群感測點）、`3d_sweep_demo.csv`（分組掃描曲線）、`Clotho_Practice_Synthetic.csv`（亦可在 Colab 練習匯入）。 點選工作台中的內建範例後，按「下載目前範例 CSV」可直接取得目前示範的完整合成資料；上傳自備檔案後不顯示此按鈕。手動選檔或拖曳匯入一律先顯示散點，不從檔名或表頭推定連線順序；需要連線時，請自行選擇曲線模式和分組欄。內建「掃描曲線範例」按鈕仍會套用已知範例的分組設定。

連線模式超過 12,000 個有效點時採分段抽樣。顯示的每段都保留首尾點，分配點數足夠時也保留各軸最小值與最大值。圖例會標明顯示的分段數，並標出因點數不足而不能保證保留極值的分段數；短暫變化仍可能需要拆分檔案檢查。

使用連線模式並指定分組欄時，空白分組值只當獨立散點（仍受抽樣上限），不推定為同一條曲線。像 `NA` 這樣的非空白字串仍是有效分組名稱。引號內的文字空白會保留，例如 `"A "` 不會與 `A` 併成一組；純空白仍視為沒有分組值，數值解析可接受前後空白。圖例與匯出的圖表紀錄會顯示抽樣前有效列的分組數、多筆組數與最大組筆數，但不輸出此摘要的分組原值。這些組別只反映画線設定，不是已驗證的元件身分或獨立樣本數；未選分組欄時，跨量測的資料列可能被連在一起。

## 現場演示：先畫圖，再做機器學習

1. 開啟內建示範，拖曳旋轉、滾輪縮放。X、Y、Z 是三個位置維度；可用顏色表示第四欄。顏色不是另一條空間軸。
2. 把自己的 CSV 拖進視窗，選欄位。不需要 Clotho 的 RRAM 表頭。建議以 UTF-8 儲存；也支援 Big5 與有 BOM 的 UTF-16。第一行使用不同的欄名，並準備至少三欄數值。若要依時間或掃描步驟連線，先依順序排列資料；無順序的樣本請用散點。
3. [開啟 Colab 教學](https://colab.research.google.com/github/xinhi6716/axiom-clotho/blob/main/apps/clotho-desktop/Clotho_CSV_ML_Colab.ipynb)：從檢查欄位、清理數值、看 3D 圖，到切分資料、訓練模型並和簡單基準比較。也可從倉庫下載 `Clotho_CSV_ML_Colab.ipynb`，在 Colab 用「檔案 → 上傳筆記本」開啟。第一次從內建範例開始；練習時再換成非敏感 CSV。Colab 使用 Google 的雲端執行環境，和離線工作台不同。

工作台的 CSV 在瀏覽器本機處理，不上傳、不用登入，也不需要 Python。工作台是資料探索工具，不會替任意 CSV 自動訓練模型。若要示範 Clotho 既有的 RRAM 模型，按工作台裡的 RRAM 連結，或開 `rram.html`。

X、Y、Z、顏色和連線分組的下拉選單都標示原始欄序。即使同名或未命名，也可用鍵盤依「第幾欄」選對來源；「資料列序號」是工具提供的座標，不是原始欄位。

不使用滑鼠時，可用「查看第一點／上一點／下一點」逐筆檢視實際畫出的點。選取點會加框；即使正投影讓兩點重合，仍能逐筆讀到原始值。也可輸入「資料列序號」直接跳到畫出的點（不是原始檔案行號）；若該列未顯示，會明確指出抽樣略過，或依各軸指出缺值、非數值、超出可繪範圍，不跳到鄰近點。原始資料預覽會移到檢視列附近，標示資料列序號和檔案行號；即使該列未畫在圖上，也能查原始欄位及相鄰列。換資料或重選圖表欄位會清除選取。滑鼠移到圖上的資料點，可同時看到「資料列」序號與原始檔案行號。行號包含欄名、空白行及 Excel 的分隔符設定行；引號內換行的記錄會顯示起訖行。欄位數或引號有誤時，也可依匯入訊息的來源行號回檔案修正。

想修正匯入資料時，可按「排除原因」篩選缺值、非數值或超出可繪範圍，再用「上一排除列／下一排除列」按原始列序查閱。不會跳到只是抽樣略過的列，同列多軸出現相同問題也只計一次。到首尾不循環，改篩選不會移動目前的檢視列。

選好資料列後，可用「下載此列 JSON（含所有欄位）」留存該單列的檢查紀錄。即使資料列因軸值不合格或抽樣而未畫出，也可以下載。紀錄包含資料列序號、原始檔案行號、檔案識別與繪圖狀態，以及依原欄序排列的解析欄位，可辨識重複或空白欄名，也不受預覽只顯示 20 欄的限制。欄值經 CSV 解析（分隔符與引號已解析、未加引號的欄值會去除首尾空白），不等於原始檔案位元組。此下載包含該列的非繪圖欄位，分享前請先檢查；原本的圖表追溯 JSON 仍只含繪圖資料。

「匯出圖表紀錄」會另存 JSON，記下目前檔名、編碼、所選欄位、視角、抽樣方式及實際畫出的點。也記下實際使用的分隔符及判定依據：由 `sep=` 指定（含原始行號）、依欄名判定（含引號外的各符號數量），或原判定失敗後以唯一欄數一致的格式改判。匯入狀態也會顯示分隔符。每點附原始行號、解碼後的軸欄位與繪圖數值；連線模式也標出畫面上連到的上一列，抽樣後可能跨過未顯示的點。上傳檔的紀錄另附實際位元組數；瀏覽器支援 Web Crypto 時，也會附原始位元組的 SHA-256（含 BOM 與換行），方便核對是否為同一版 CSV。SHA-256 無法計算時記為 null；內建範例不假稱來自上傳檔。檔案與摘要都不會傳出瀏覽器。JSON 不包含未繪出的列，也不是原始 CSV 備份。匯出檔仍在本機，分享前請檢查檔名與資料值。

圖表紀錄也區分單色、連續色階、類別配色，列出抽樣前可繪製資料的配色筆數與色階設定。缺值與超出繪圖數值範圍可能同色，但每個顯示點的 `colorStatus` 會區別兩者；類別超出調色盤也會另標記。類別名稱不會寫進這項新紀錄。 「觀察平面」可在 3D 透視與 X–Y／X–Z／Y–Z 正投影之間切換。正投影中被省略的軸不影響點的位置或大小；仍畫出符合原三軸設定的相同資料，顏色選擇也不變。回到 3D 會保留原本的轉向。圖表紀錄會寫下所選投影。

略過資料時，圖例和 JSON 的 `axisExclusions` 會依 X、Y、Z 分列缺值、非數值與超出可繪範圍（含非零值縮成 0）的筆數。同一筆可能同時違反多軸，因此各軸筆數相加不等於被排除的總列數；不附被排除欄位的原始內容。

「下載排除統計 JSON」只存彙總，不含原始列值、欄名、檔名或雜湊。以全部解析資料列為分母，分開記錄因軸值排除、有效但抽樣未畫出，以及沒有可繪的數值欄而未進行軸值判定的資料列。同一原欄位選在多軸時只計一次；同列仍可能有多種排除原因，不能直接加總原因筆數。即使找不到共通有效的資料列，也可以下載統計。

### 用同一份 CSV 看出資料清理的差異

把 `samples/Clotho_Practice_Synthetic.csv` 拖進工作台，選 X `voltage_V`、Y `anneal_C`、Z `pulse_us`、顏色 `current_uA`。再把同一份檔案上傳到 Colab 的第 ① 格，不用在第 ② 格改欄名。工作台會畫出 718 點，Colab 會畫出 715 點：後者另刪兩筆重複列，並跳過一筆缺少顏色值的資料。點數不同不代表讀檔失敗。

接著可直接下載 [UCI 混凝土抗壓強度 CSV](https://archive.ics.uci.edu/static/public/165/data.csv) 或 [UCI 建築能源效率 CSV](https://archive.ics.uci.edu/static/public/242/data.csv)。這兩份資料上傳到 Colab 後會先畫圖；若要建模，請先定義要預測什麼、哪些觀測必須一起切分。

## RRAM 模型：三分鐘演示

1. 開啟工作台右上角的「模型演示」，進入後預設是 **① 觸界**。切兩條同配方、不同脈衝順序的序列，解釋「兩個等量反向脈衝，碰到邊界後竟然抵銷不了」。看上方兩種模型的留出 MAE。
2. 切到 **② 邊界設錯**，讓大家看誤差排名反轉；再切 **③ 不觸界**，看兩模型持平。
3. 現場從 `samples` 開啟 `04_predict_no_truth.csv`。任選一條序列，匯出全部預測；沒有提供測試電流仍會預測，但不會顯示 MAE。也可以修改一個訓練電流後重匯入，觀察預測值改變；同名檔案且仍有原序列時會保留選取。

| 可直接匯入的資料 | 內容 |
| --- | --- |
| `01_rail_active.csv` | 有限狀態觸界 |
| `02_wide_rail.csv` | 生成機制沒有設這組邊界 |
| `03_interior.csv` | 小脈衝、不觸界 |
| `04_predict_no_truth.csv` | 同一觸界案例，移除全部測試真值 |

四組皆是合成資料，由倉庫的 [RRAM state-prior stress replay](../../tools/replay_rram_state_prior_stress.py) 的生成規則匯出，不含量測或私人資料。每組 20 條訓練序列、8 條留出測試序列。這是可以重新訓練和做推論的教學用模型，尚未執行 TabPFN 對照，也沒有估計 SET/RESET 或做完整元件物理驗證。

## RRAM 模型的自備 CSV

UTF-8 逗號分隔，第一行：

```csv
split,recipe,device,step,voltage,pulse_1,pulse_2,current
```

- `split` 是 `train` 或 `test`；配方和序列不得跨切分。 `recipe` 是一個數值製程描述量；細節可先照範例格式。
- `device` 是一條序列的唯一 ID；相同 ID 的配方與兩個脈衝須一致。 `step` 從 0 開始、不可重複或跳號，以它決定曲線連線方向。
- `voltage` 用 V；兩個 `pulse` 是無因次狀態增量，不是以 V 填入的脈衝振幅。所有 `current` 用同一個單位。訓練電流必填，測試電流可留空。空值不當成 0。
- 至少兩個不同訓練配方，且須有足夠不同的脈衝歷程以辨識四個係數。最多 20,000 筆／5 MB。不接收欄位內有逗號或換行的 Excel 自訂文字。
- 模型以初始狀態 0.5 加上兩個脈衝；有界版每步限制在 [0,1]。兩組用相同四項特徵結構、各自只用 train 做最小平方法；同一測試資料並行預測。留出 MAE 只用有真值的點，由點、序列、配方逐層等權彙總，畫面會列出整體涵蓋量，也會另列目前序列的有真值點數與 MAE；切換序列不會改變上方整體分數。
- 圖上的黑色白邊點是實測值，即使與預測重疊仍會顯示。長序列只為孤立的實測值保留點標記；實測曲線不跨過沒有真值的步驟。

有 Node.js 的開發者可執行 `node apps/clotho-desktop/test_model.cjs` 重跑四份資料、驗證重新擬合與測試標籤隔離。

3D 匯入：沒有明確的 `sep=` 指令時，若欄名推測的分隔符無法解析，僅在另一個
欄名中出現的分隔符能唯一解析為規則表格（至少兩個資料列、兩個欄位）時改用該符號。
若有歧義或資料列不足，請加上正確的 `sep=` 指令，或重新匯出 CSV。

若原始 CSV 中兩個不同數值轉成瀏覽器的數值格式後落在相同軸座標，圖下會標出受影響的軸。原始資料列仍保留；若要比較極接近的時間戳或大型整數，先在外部以精確算術減去共同基準，再匯入差值。

### Reapply chart settings without exporting data

Import the CSV, set the axes/color/group, mode and camera, then use **下載圖表設定** to download a small JSON. To restore, import the same CSV bytes (the name can differ), then select the JSON using **套用圖表設定**. Both operations run in the browser; no settings are transmitted or automatically persisted. The file includes original one-based column ordinals and an SHA-256 fingerprint/byte count, but no filename, header text, source rows, or plotted coordinates. A fingerprint can flag a match to a known file; do not publish it if that association is sensitive. Even differences in line endings reject a restore. If the browser does not expose SHA-256, basic CSV viewing works but these two settings controls remain disabled.
