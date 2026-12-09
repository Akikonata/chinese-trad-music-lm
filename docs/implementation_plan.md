# 中国传统风格符号音乐小模型实施计划（Colab Pro 版）

## Goal Description

构建一个可在 **Google Colab Pro（L4 24GB / A100 40GB）** 上端到端完成数据构建、训练微调、推理生成与音频渲染的**中国传统风格符号音乐小模型**。

核心目标：
1. **中文条件可控生成**：支持通过中文自然语言或结构化标签（如地域风格、五声调式「宫/商/角/徵/羽」、拍号、速度、情绪、主奏乐器）生成符合中国传统审美与五声调式规律的乐曲。
2. **符号乐谱表示（ABC Notation）**：以文本化的 ABC 乐谱作为模型输出，天然保留小节线、拍号、调号、反复记号和倚音/装饰音，且可直接转为标准 MIDI 和五线谱/简谱。
3. **民乐音源渲染**：通过 `ABC → MIDI → 民乐编配增强 → FluidSynth + 民乐 SoundFont (SF2)` 自动输出可试听的古筝、竹笛、二胡、琵琶等传统音色 WAV/MP3 音频。
4. **Colab 工程友好**：全流程适配 Google Drive 持久化与断点续训，单次完整微调控制在 30–60 分钟内。

```mermaid
flowchart LR
    A["公开中国传统音乐语料<br/>(Essen China / 中国民歌集)"] --> B["数据清洗与格式统一<br/>(Kern/MIDI → 标准 ABC)"]
    B --> C["中国乐理自动标注器<br/>(宫商角徵羽/落音/偏音/地域/移调增强)"]
    C --> D["Colab Pro LoRA 微调<br/>(Qwen2.5-1.5B/3B-Instruct, bf16)"]
    D --> E["中文提示词推理<br/>(生成 ABC 乐谱 + 语法校验)"]
    E --> F["民乐编配与渲染<br/>(MIDI + 装饰音/古筝伴奏 + SF2 音源)"]
    F --> G["输出成果<br/>(ABC / MIDI / WAV 音频)"]
```

---

## 技术选型与 Colab Pro 算力评估

### 为什么选「ABC 乐谱 + 轻量中文 LLM LoRA」

| 维度 | 方案 A（V1 主方案）：ABC 乐谱 + Qwen2.5-1.5B/3B LoRA | 方案 B：从零训练 MIDI-REMI Transformer |
| :--- | :--- | :--- |
| **中文提示词控制** | 原生强中文理解，直接支持“江南雨巷、D徵调式、竹笛舒缓” | 需额外设计条件编码器或离散标签词表，泛化弱 |
| **五声调式与乐句结构** | ABC 显式编码小节线、调号、拍号与倚音，结构工整 | 容易出现拍子漂移、乐句散乱 |
| **数据需求量** | 2,000+ 首原曲经移调增强至 ~10,000 条即可收敛 | 通常需要数万首以上 MIDI 才能稳定生成 |
| **Colab Pro 训练耗时** | L4 24GB：约 40–60 分钟；A100 40GB：约 15–25 分钟 | 视规模需数小时，且调参成本高 |

### Colab Pro 显存与训练预算预估

- **模型**：`Qwen/Qwen2.5-1.5B-Instruct`（默认）或 `Qwen/Qwen2.5-3B-Instruct`
- **精度与微调配置**：`bf16` + LoRA（`r=32, lora_alpha=64`, 目标模块 `q/k/v/o/gate/up/down_proj`）+ Gradient Checkpointing
- **序列长度**：`max_seq_length = 1024`（足以容纳 16–48 小节完整传统乐曲的 ABC 文本）
- **显存占用**：
  - `1.5B + LoRA (bf16)`：约 8–11 GB（**L4 24GB 轻松跑 `batch_size=8`**, `grad_accum=2`）
  - `3B + LoRA (bf16)`：约 14–18 GB（**L4 24GB / A100 40GB 均可稳定训练**）
- **防断线策略**：挂载 Google Drive，每 `200 steps` 自动保存 Checkpoint（仅保留最近 3 个以节省空间），支持 `resume_from_checkpoint=True` 一键续训。

---

## 数据集与乐理标注方案

### 1. 公开数据源组合

1. **核心语料 — Essen Folksong Collection 中国民歌子集**（GitHub: `humdrum-data/essen`）
   - 包含 `china/han`（汉族民歌）、`china/shanxi`（山西民歌）、`china/natmin`（少数民族民歌）共约 **2,200+ 首**经典中国传统旋律。
2. **扩展语料（后续可选增强）**：
   - **Anthology of Chinese Folk Songs**（GitHub: `m-july/Anthology-of-Chinese-Folk-Songs-v251103`）
   - **CCMusic Database**（Hugging Face: `ccmusic-database`）

### 2. 中国传统乐理自动标注器

- **五声调式判定（宫/商/角/徵/羽）**：结合全曲音级时值权重分布 + 结尾落音综合判定主调式，计算五声纯度与偏音类型（纯五声 / 清乐 / 雅乐 / 燕乐）。
- **地域与体裁标签**：从 Essen 元数据映射为中文地域风格。
- **移调数据增强**：移调至 C / D / F / G / A 宫系统并按原曲 ID 分组划分训练集（90%）与验证集（10%）。

### 3. 验收指标

- ABC 语法合法可解析率 **≥ 95%**
- 生成作品五声骨干音占比均值 **≥ 85%**
- 提示词指定调式与拍号遵从率 **≥ 80%**
- 训练集抄袭率（连续 16 音程完全重合）**< 5%**
