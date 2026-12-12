# Axiom Clotho

[English](README.md) · **繁體中文**

Clotho 在本機為分組的半導體資料（支援的 RRAM 或 FET 量測，或特徵 CSV）建模，評估時讓相依的元件、晶圓或批次留在同一組。

<a id="begin"></a>
<a id="先選擇要使用的版本"></a>

## 安裝並執行 demo

以 Python 3.10 以上版本建立獨立環境。[v0.3.0b7](https://github.com/xinhi6716/axiom-clotho/releases/tag/v0.3.0b7) 已凍結；`main` 包含後續的 Python 和原生 Rust 開發。

先下載釋出版並建立虛擬環境：

```text
git clone --branch v0.3.0b7 https://github.com/xinhi6716/axiom-clotho.git clotho-source
cd clotho-source
python -m venv .venv
```

**Windows（PowerShell 或命令提示字元）**：直接執行虛擬環境內的程式，不必啟用環境，也不用更動 PowerShell 執行原則。

```powershell
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\clotho.exe tabular demo --out runs/demo
```

**macOS／Linux**：

```bash
. .venv/bin/activate
python -m pip install .
clotho tabular demo --out runs/demo
```

開啟 `runs/demo/report.html`。Demo 使用合成資料擬合模型。

## 從量測到預測

<picture>
  <source media="(prefers-color-scheme: dark) and (max-width: 600px)" srcset="docs/assets/clotho-workflow-zh-TW-dark-mobile.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/clotho-workflow-zh-TW-light-mobile.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/clotho-workflow-zh-TW-dark.svg">
  <img src="docs/assets/clotho-workflow-zh-TW-light.svg" width="100%" alt="整理元件特徵與訓練端點、檢查計畫、擬合並預測，最後以日後觀測值計分，不重新擬合。">
</picture>

Clotho 不推測物理單位、不建立因果識別，也不保證新元件上的效能。範例皆為合成資料。

## 更多資訊

- [使用指南](docs/GUIDE.zh-TW.md)：分組 CSV、RRAM 與 FET 量測、原生 Rust、產物與適用範圍
- [Windows 離線 CSV 工作台與 Colab 教學](apps/clotho-desktop/README.md)
- [範例一覽](examples/README.md) · [Python 指令參考](docs/USAGE_REFERENCE.md) · [版本下載](https://github.com/xinhi6716/axiom-clotho/releases)

[MIT](LICENSE)。相依套件保留各自授權。
