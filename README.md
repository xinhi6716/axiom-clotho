# Axiom Clotho

**English** · [繁體中文](README.zh-TW.md)

Clotho fits local models on grouped semiconductor data (supported RRAM or FET measurements, or a feature CSV) and keeps related devices, wafers or batches together during evaluation.

<a id="begin"></a>
<a id="choose-the-version-you-mean"></a>

## Install and run the demo

Use Python 3.10+ in a clean environment. The [v0.3.0b7 release](https://github.com/xinhi6716/axiom-clotho/releases/tag/v0.3.0b7) is frozen; `main` contains later Python and native Rust work.

```bash
git clone --branch v0.3.0b7 https://github.com/xinhi6716/axiom-clotho.git clotho-source
cd clotho-source
python -m venv .venv
# POSIX; on Windows Command Prompt: .venv\Scripts\activate.bat
. .venv/bin/activate
python -m pip install .
clotho tabular demo --out runs/demo
```

Open `runs/demo/report.html`. The demo fits models on invented data.

## From measurements to predictions

<picture>
  <source media="(prefers-color-scheme: dark) and (max-width: 600px)" srcset="docs/assets/clotho-workflow-en-dark-mobile.svg">
  <source media="(max-width: 600px)" srcset="docs/assets/clotho-workflow-en-light-mobile.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/clotho-workflow-en-dark.svg">
  <img src="docs/assets/clotho-workflow-en-light.svg" width="100%" alt="Prepare device features and training targets, inspect the plan, fit and predict, then score later outcomes without refitting.">
</picture>

Clotho does not infer physical units, establish causality, or guarantee performance on new devices. Example data are synthetic.

## Learn more

- [Guide](docs/GUIDE.md): grouped CSVs, RRAM and FET measurements, native Rust, outputs and limits
- [Windows offline CSV app and Colab lesson](apps/clotho-desktop/README.md)
- [Examples](examples/README.md) · [Python reference](docs/USAGE_REFERENCE.md) · [Releases](https://github.com/xinhi6716/axiom-clotho/releases)

[MIT](LICENSE). Dependencies keep their own licenses.
