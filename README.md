# 中国传统风格符号音乐小模型（Chinese Traditional Music LM）

基于 **ABC 乐谱表示 + 轻量中文大语言模型 LoRA 微调（Qwen2.5-1.5B/3B-Instruct）** 的中国传统风格音乐生成项目，专为 **Google Colab Pro（L4 24GB / A100 40GB）** 设计，支持中文自然语言/标签条件控制（地域风格、宫商角徵羽五声调式、拍号、氛围、主奏乐器）与民乐音源自动渲染。

## 项目结构

```text
chinese-trad-music-lm/
├── notebooks/
│   ├── 01_data_prep.ipynb        # Colab: 下载 Essen 中国民歌、五声调式自动标注、移调增强、导出 SFT 数据集
│   ├── 02_train_colab.ipynb      # Colab Pro: Qwen2.5-1.5B/3B LoRA 微调 + Google Drive 自动断点续训
│   └── 03_infer_and_render.ipynb # Colab: 中文提示词推理 + 民乐编配 + FluidSynth SF2 音频渲染与 Gradio 试听
├── src/
│   ├── __init__.py
│   ├── music_theory_zh.py        # 中国五声调式识别（宫商角徵羽/偏音）、ABC 清洗校验与移调增强
│   ├── dataset_builder.py        # Essen **kern / MIDI / ABC 统一解析与中文指令 SFT JSONL 构建
│   ├── audio_renderer.py         # ABC → MIDI + 民乐乐器映射 + 古筝五声伴奏 + FluidSynth WAV 渲染
│   └── eval_metrics.py           # 自动化量化评测（ABC 合法率、五声纯度、提示词遵从率、新颖度）
├── tests/
│   └── test_pipeline.py          # 本地自动化单元测试与渲染冒烟测试
├── requirements.txt
└── README.md
```

## 快速开始（Colab Pro 端到端流程）

### 方式 A：在 Google Colab 一键直达运行（推荐）
直接点击下方链接在 Colab 打开，无需手动上传代码（已自动配置 `REPO_URL` 同步到 Google Drive）：
1. **数据准备（CPU 即可）**：[Open 01_data_prep.ipynb in Colab](https://colab.research.google.com/github/Akikonata/chinese-trad-music-lm/blob/main/notebooks/01_data_prep.ipynb)
2. **LoRA 微调（选择 L4 / A100 GPU）**：[Open 02_train_colab.ipynb in Colab](https://colab.research.google.com/github/Akikonata/chinese-trad-music-lm/blob/main/notebooks/02_train_colab.ipynb)
3. **推理与民乐渲染（Gradio 试听）**：[Open 03_infer_and_render.ipynb in Colab](https://colab.research.google.com/github/Akikonata/chinese-trad-music-lm/blob/main/notebooks/03_infer_and_render.ipynb)

### 方式 B：直接上传到 Google Drive
1. 将整个 `chinese-trad-music-lm` 目录上传至 Google Drive 的 `MyDrive/zh_music_lm/repo`。
2. 保持 Notebook 中的 `REPO_URL = ''`（留空），按顺序运行 `01_data_prep.ipynb` → `02_train_colab.ipynb` → `03_infer_and_render.ipynb` 即可。

### 各阶段耗时参考
- **01 数据准备**（CPU 即可）：约 3–5 分钟，自动克隆 `humdrum-data/essen` 中国子集（`han` / `shanxi` / `natmin`），标注五声调式与偏音，并移调增强至 C/D/F/G/A 宫系统。
- **02 LoRA 微调**（L4 / A100 GPU）：约 20–50 分钟完成 `Qwen2.5-1.5B-Instruct`（可一键切换 `3B`）4 Epoch 微调。
- **03 推理与民乐渲染**：输入中文提示词实时生成 ABC 乐谱、可选叠加古筝五声分解和弦伴奏，输出可试听 WAV 与 MIDI。

## 民乐 SoundFont (SF2) 配置说明

渲染脚本支持以下优先级自动查找音色库：
1. 你在 Google Drive 放入的专用民乐 SF2（推荐免费开源的 **DSK Asian DreamZ SF2**，含古筝、琵琶、二胡、竹笛、阮等音色，放到 `MyDrive/zh_music_lm/soundfonts/dsk_asian_dreamz.sf2`）
2. 系统/Colab 默认安装的 `FluidR3_GM.sf2` 或 `GeneralUser GS`（`apt-get install fluidsynth fluid-soundfont-gm`）

## 本地开发与测试

```bash
pip install -r requirements.txt
pytest tests/test_pipeline.py -v
```
