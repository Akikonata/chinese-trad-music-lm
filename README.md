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

专用文件优先从 `MyDrive/zh_music_lm/soundfonts/` 读取，缺失时才尝试源站下载。Colab IP 遇到 `HTTP 403` 时，在本地浏览器通过可用的网络连接下载以下文件，上传到这个 Drive 目录，然后重跑音色检查格。已有有效缓存不会再次联网。

| 文件 | 来源与署名 | 实测 Bank / Program（0 起算） |
| --- | --- | --- |
| `OLPC_Guzheng.sf2` | [Mr Fuzzywump；采样 Lisa Lim](https://musical-artifacts.com/artifacts/3077)，页面标注 CC Attribution 3.0 | 1 / 107 |
| `MFA_Pipa.sf2` | [Mr Fuzzywump](https://musical-artifacts.com/artifacts/3060)，页面标注 CC Attribution 3.0 | 32 / 105 |
| `PattingtheStar_Qudi.sf2` | [pattingthestar、Yingchun Soul](https://musical-artifacts.com/artifacts/8028)，页面标注 CC0 | 0 / 0 |
| `Voice_Erhu.sf2` | [Simone Piervergili](https://musical-artifacts.com/artifacts/9168)，页面标注 Public Domain | 0 / 0 |

**Voice Erhu 是作者用人声模仿二胡的音色，并非真实二胡录音采样。** 唢呐未配备专用 SF2，继续使用 GM 音色。库文件未纳入 Git 仓库，使用时保留来源署名。

渲染器从 SF2 的预置表读取实际 Bank/Program，关闭演奏技法时同样生效；导出的 MIDI 保留 GM 编号，方便导入 DAW。通用备选为系统安装的 `FluidR3_GM.sf2` / `GeneralUser GS`。非 GM 多音色库（如 Asian DreamZ）不能仅靠改文件名保证正确映射。

Notebook 默认先检查全部四个文件，再用固定短句验收各音色的非静音输出，最后加载模型。音色验收使用 `require_dedicated=True`，失败时明确报错；一般创作仍允许 GM 备选。`+expr` 仅表示 MIDI 演奏技法已启用，具体音色看后端中的 SF2 文件名。下载器可通过 `source_urls={'dizi': 'https://...'}` 指定经核实的备用直链，不内置未经验证的镜像。

## 本地开发与测试

```bash
pip install -r requirements.txt
pytest tests -v
```
