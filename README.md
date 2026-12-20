# Podcast Copilot

> **本地优先的 AI 播客剪辑 Agent（CLI 驱动 · 非破坏性处理 · Audacity 无缝协作）**
>
> **Local-first AI Podcast Editing Agent (CLI-driven · Non-destructive · Seamless Audacity Workflow)**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FFmpeg](https://img.shields.io/badge/Audio-FFmpeg%20%2F%20FFprobe-007808?logo=ffmpeg&logoColor=white)
![Audacity](https://img.shields.io/badge/Output-Audacity%20Labels%20%2B%20EDL-0000CC)
![Status](https://img.shields.io/badge/Phase%201%20(V0.1)-Completed-brightgreen)

---

## 简介 / Overview

**Podcast Copilot** 是一个面向播客创作者的本地优先 AI 剪辑助手。项目采用 **通用剪辑引擎 × 节目档案（Podcast Profile）× 单期指令（Episode Brief）** 三层解耦设计：只需一条命令输入单轨或多轨原始录音，内置的 ReAct Agent 会自动完成 **轨道探测 → 多轨对齐 → 降噪与响度规范化 → 语音转写 → 分段内容分析 → 输出可直接导入 Audacity 的保留/删除标签（`.txt`）与结构化 `edl.json`**。

所有原始音频全程只读不改动，最终剪辑决定权始终保留在 Audacity 中的创作者手里。

**Podcast Copilot** is a local-first AI podcast editing agent designed for podcast creators. Built around a three-layer architecture (**Generic Editing Engine × Podcast Profile × Episode Brief**), its built-in ReAct Agent takes single-track or multi-track raw recordings and automatically orchestrates **track inspection → multi-track alignment → denoising & loudness normalization → speech-to-text transcription → chunked editorial analysis → Audacity-ready `[KEEP]`/`[DEL]` label files (`.txt`) & structured `edl.json`**.

All source recordings remain strictly read-only, keeping final editorial control in the creator's hands inside Audacity.

---

## 核心特性 / Key Features

- **非破坏性工作区 / Non-Destructive Episode Workspace**
  - 每次运行自动创建独立目录 `workspace/<episode_id>/`，原始录音仅做只读登记，并在结束时校验 SHA-256 哈希确保零修改。
  - Every run creates an isolated `workspace/<episode_id>/` directory; source files are registered read-only and verified via SHA-256 on completion.
- **智能多轨对齐 / Multi-Track Alignment (`align_tracks`)**
  - 自动识别单轨/多轨拓扑；支持现场串音（波形互相关）与远程分轨（VAD 轮替对话 Turn-Taking）双策略对齐、长音频时钟漂移检测以及手动偏移量覆盖。
  - Automatically distinguishes single-track vs. multi-track inputs; combines waveform cross-correlation (acoustic bleed) and VAD turn-taking (remote recordings), with clock-drift detection and manual offset overrides.
- **可插拔降噪与广播级响度规范化 / Pluggable Denoising & Loudness Normalization (`denoise_audio`)**
  - 内置 FFmpeg `highpass + afftdn + loudnorm (-16 LUFS)` 滤波链，支持 `gentle` / `standard` / `strong` 三档，并预留 `DenoiseBackend` 抽象接口以无缝扩展 DeepFilterNet 等引擎。
  - Built-in FFmpeg filter chain (`gentle` / `standard` / `strong`) with EBU R128 `-16 LUFS` loudness normalization, plus an extensible `DenoiseBackend` interface.
- **多后端语音转写与长音频自动切片 / Pluggable ASR with Auto-Chunking (`transcribe_audio`)**
  - 支持 **MiniMax (`asr-1.0`)**、**OpenAI Whisper** 与离线 **Local Whisper (`faster-whisper`)**；多轨场景支持 `per_track` 逐轨转写与 `mixed` 混音说话人分离（节省约 50% API 成本）。
  - Supports **MiniMax (`asr-1.0`)**, **OpenAI Whisper**, and offline **Local Whisper (`faster-whisper`)**; auto-splits long audio and supports both `per_track` and cost-saving diarized `mixed` modes.
- **节目档案与 RSS/网页自动同步 / Podcast Profiles & RSS/Web Auto-Sync**
  - 内置《日常重启》（`richang_chongqi`）、`conversation`、`interview`、`solo` 模板；支持从 RSS Feed 或播客主页（小宇宙、Apple Podcasts 等）一键初始化或增量同步 YAML 档案，同时通过 `locked_fields` 保护人工确认的剪辑规则不被覆盖。
  - Ships with built-in templates (`richang_chongqi`, `conversation`, `interview`, `solo`) and supports initializing/syncing YAML profiles from RSS feeds or podcast webpages while protecting user-confirmed preferences via `locked_fields`.
- **长程 Agent 安全护栏 / Long-Run Agent Guardrails**
  - 内置最大步数限制、受控沙盒 `bash` 工具、结构化全链路轨迹日志 `logs/trace.jsonl`，以及 **两阶段自动上下文压缩**（`tool_prune` 裁剪旧工具载荷 + `llm_summary` / `fallback_summary` 生成工作记忆检查点），防止长播客任务触发 Token 溢出。
  - Features max-step guards, a sandboxed `bash` tool, append-only `logs/trace.jsonl` tracing, and **two-stage automatic context compaction** (`tool_prune` + `llm_summary` / `fallback_summary`) with overflow retry recovery.

---

## 系统架构与主流程 / Architecture & Workflow

### 1. 分层系统架构 / Layered System Architecture

```mermaid
flowchart TB
    subgraph entry ["Interaction Layer / 交互入口层"]
        CLI["CLI: podcast-copilot (Phase 1)"]
        Feishu["Feishu Bot via WebSocket (Phase 2)"]
    end

    subgraph agentCore ["Python Agent Core / Agent 核心引擎"]
        Runtime["ReAct Runtime Loop & Guardrails"]
        Compact["Two-Stage Context Compaction"]
        PromptBuilder["Prompt & Policy Builder"]
        LLM["OpenAI-Compatible LLM Provider"]
    end

    subgraph toolLayer ["Tool Registry / 工具注册表"]
        TInspect["inspect_audio"]
        TAlign["align_tracks"]
        TDenoise["denoise_audio"]
        TASR["transcribe_audio"]
        TLabel["write_audacity_labels"]
        TBash["bash (sandboxed)"]
    end

    subgraph stateLayer ["Workspace & Memory / 工作区与记忆层"]
        Profiles["Podcast Profiles (YAML + RSS/Web Sync)"]
        EpWork["Episode Workspace (Non-destructive + trace.jsonl)"]
        Feedback["Feedback Memory & EDL Render (Phase 3)"]
    end

    CLI --> Runtime
    Feishu -.-> Runtime
    Profiles --> PromptBuilder
    Feedback -.-> PromptBuilder
    PromptBuilder --> Runtime
    Runtime <--> Compact
    Runtime <--> LLM
    Runtime --> toolLayer
    toolLayer <--> EpWork
```

### 2. 单次任务执行主流程 / Main Execution Loop

```mermaid
flowchart TD
    Start["Receive audio input & instruction<br/>接收音频输入与剪辑指令"] --> Normalize["Normalize inputs → EpisodeWorkspace<br/>输入归一化并创建非破坏性工作区"]
    Normalize --> LoadProfile["Load Podcast Profile & Episode Brief<br/>加载节目档案与单期需求"]
    LoadProfile --> Inspect["inspect_audio<br/>探测轨道形态、时长、采样率与电平"]
    Inspect --> TrackBranch{"Single-track or Multi-track?<br/>单轨还是多轨？"}

    TrackBranch -->|"Multi-track / 多轨"| Align["align_tracks<br/>波形互相关 / VAD 轮替对齐"]
    Align --> AlignCheck{"Confidence OK?<br/>置信度达标？"}
    AlignCheck -->|"Low / 低置信度"| ManualHint["Report uncertainty & ask manual offset<br/>报告低置信度并提示手动偏移"]
    AlignCheck -->|"OK / 达标"| DenoiseBranch{"Need denoise?<br/>需要降噪？"}

    TrackBranch -->|"Single-track / 单轨"| DenoiseBranch
    DenoiseBranch -->|"Yes / 是"| Denoise["denoise_audio<br/>FFmpeg 降噪 + -16 LUFS 响度规范"]
    DenoiseBranch -->|"No / 否"| LabelBranch{"Need KEEP/DEL labels?<br/>需要生成剪辑标签？"}
    Denoise --> LabelBranch

    LabelBranch -->|"Yes / 是"| Transcribe["transcribe_audio<br/>MiniMax / OpenAI / Local Whisper 转写"]
    Transcribe --> Analyze["Chunked LLM Editorial Analysis<br/>结合节目档案与指令分段分析逐字稿"]
    Analyze --> WriteLabels["write_audacity_labels<br/>输出 audacity_labels.txt & edl.json"]
    WriteLabels --> Finish["Verify input hashes & output summary<br/>校验源文件未篡改并输出报告"]

    LabelBranch -->|"No / 否"| Finish
    ManualHint --> Finish
```

> **规则优先级 / Policy Priority**：单期显式指令（Episode Instruction） ＞ 节目档案偏好（Podcast Profile） ＞ 通用默认规则（Default Rules）。

---

## 项目结构图 / Project Structure

```text
postcast-copilot/
├── pyproject.toml                        # 项目配置、依赖声明与 CLI 入口 / Package metadata, dependencies & console script
├── .env.example                          # 环境变量配置模板 / Environment variable template
├── plan/
│   ├── PLAN.md                           # 架构设计文档与分阶段路线图 / Architecture plan & roadmap
│   └── TASKS.md                          # 任务分解与验收清单 / Task breakdown & checklist
├── templates/                            # 内置播客节目档案模板 / Built-in podcast profile YAML templates
│   ├── richang_chongqi.yaml              # 《日常重启》双人对谈模板 / Real show template ("Richang Chongqi")
│   ├── conversation.yaml                 # 通用双人/多人聊天模板 / General casual conversation template
│   ├── interview.yaml                    # 访谈节目模板 / Interview podcast template
│   └── solo.yaml                         # 单人口播模板 / Solo show template
├── scripts/
│   └── generate_demo_audio.py            # 生成可试听的单轨/带偏移多轨测试音频 / Generate synthetic demo audio samples
├── src/podcast_copilot/
│   ├── cli.py                            # Typer CLI 入口 (run / profile / tools / info) / CLI entrypoint
│   ├── config.py                         # Pydantic Settings 配置管理 / Env & .env configuration loader
│   ├── inputs.py                         # 单文件/多文件/说话人映射/目录输入归一化 / Input normalization
│   ├── workspace.py                      # 非破坏性单期工作区、清单与 SHA-256 校验 / Non-destructive workspace manager
│   ├── agent/
│   │   ├── llm.py                        # OpenAI 兼容 Tool Calling 客户端 / OpenAI-compatible LLM client
│   │   ├── prompts.py                    # System Prompt 与规则优先级组装 / System prompt & policy builder
│   │   ├── compaction.py                 # Token 估算与两阶段对话上下文压缩 / Token estimator & 2-stage compaction
│   │   └── runtime.py                    # ReAct 主循环、异常重试与 trace 记录 / ReAct Agent runtime loop
│   ├── tools/
│   │   ├── base.py                       # BaseTool / ToolResult / ToolRegistry 协议 / Unified tool abstractions
│   │   ├── inspect.py                    # inspect_audio: ffprobe 轨道与形态探测 / Audio topology & metadata probe
│   │   ├── align.py                      # align_tracks: 波形互相关 + VAD 轮替对齐 / Multi-track alignment engine
│   │   ├── denoise.py                    # denoise_audio: FFmpeg 降噪 + 响度规范 / Denoising & LUFS normalization
│   │   ├── transcribe.py                 # transcribe_audio: 分轨/混音转写与合并 / Multi-mode transcription tool
│   │   ├── audacity.py                   # write_audacity_labels: 分段分析与标签导出 / Chunked analysis & Audacity labels
│   │   └── bash.py                       # bash: 限目录、限超时、拦截高危命令的沙盒 / Sandboxed shell tool
│   ├── providers/
│   │   └── asr.py                        # ASR 抽象与实现 (MiniMax / OpenAI / Local Whisper) / Pluggable ASR backends
│   ├── memory/
│   │   ├── profile.py                    # PodcastProfile 模型、YAML 读写与字段锁定 / Profile schema & locked_fields
│   │   └── profile_sync.py               # RSS XML / 播客网页抓取与增量合并 / RSS & webpage profile sync
│   └── integrations/                     # 预留外部集成（Phase 2 飞书机器人） / External integrations (Phase 2 Feishu)
├── tests/                                # 单元测试与合成音频端到端测试 / Unit & synthetic-audio integration tests
├── profiles/                             # (运行时生成，git ignored) 用户自定义节目档案 / User-saved YAML profiles
└── workspace/                            # (运行时生成，git ignored) 单期非破坏性工作区 / Per-episode run workspaces
    └── <episode_id>/
        ├── input/manifest.json           # 原始音轨只读索引与哈希 / Read-only source references & SHA-256 hashes
        ├── artifacts/                    # 对齐/降噪音轨、逐字稿、标签、EDL 与汇总报告 / All derived outputs
        └── logs/trace.jsonl              # 每步 LLM 调用、工具执行与上下文压缩轨迹 / Structured JSONL execution trace
```

---

## 快速开始 / Quick Start

### 1. 环境依赖 / Prerequisites

- **Python 3.11+**
- **FFmpeg & FFprobe**（必须位于系统 `PATH` 中 / must be available in `PATH`）：

```bash
# macOS (Homebrew)
brew install ffmpeg

# Ubuntu / Debian
sudo apt update && sudo apt install -y ffmpeg
```

### 2. 安装项目 / Installation

```bash
# 克隆并进入项目目录 / Clone & enter the repository
git clone <your-repo-url>
cd postcast-copilot

# 创建虚拟环境并可编辑安装 / Create virtualenv & install in editable mode
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 可选：启用离线本地 Whisper 转写 / Optional: install offline faster-whisper ASR
# pip install -e ".[local-asr]"
```

### 3. 配置环境变量 / Configuration

复制 `.env.example` 为 `.env` 并填入你的 API Key（`.env` 已在 `.gitignore` 中，不会被提交）：

Copy `.env.example` to `.env` and fill in your API credentials (`.env` is git-ignored):

```bash
cp .env.example .env
```

核心配置项说明 / Key Environment Variables:

| 变量名 / Variable | 默认值 / Default | 说明（中文） | Description (English) |
| --- | --- | --- | --- |
| `LLM_API_KEY` | *(required)* | OpenAI 兼容 LLM 接口密钥 | API key for OpenAI-compatible LLM endpoint |
| `LLM_BASE_URL` | `https://api.deepseek.com` | LLM 服务 Base URL | Base URL for the LLM provider |
| `LLM_MODEL` | `deepseek-chat` | Agent 主循环使用的模型名 | Model name used by the Agent runtime |
| `ASR_PROVIDER` | `minimax` | 语音转写后端：`minimax` \| `openai` \| `local_whisper` | ASR backend provider |
| `ASR_API_KEY` | *(fallback to LLM/OpenAI key)* | 云端 ASR 密钥 | API key for cloud ASR |
| `ASR_BASE_URL` | `https://api.minimax.cn` | ASR 服务地址（MiniMax 国际版填 `https://api.minimax.io`） | Cloud ASR base URL |
| `ASR_MODEL` | `asr-1.0` | 转写模型（OpenAI 填 `whisper-1`，本地填 `small`/`medium`） | ASR model name |
| `LLM_MAX_CONTEXT_TOKENS` | `64000` | 上下文预算上限（达到 75% 自动触发压缩） | Context token budget (auto-compacts at 75%) |
| `PODCAST_COPILOT_MAX_AGENT_STEPS` | `20` | 单次运行最大工具调用步数 | Maximum Agent tool-calling steps per run |

运行环境自检 / Verify your installation and configuration:

```bash
podcast-copilot info
```

---

## 使用示例 / Usage Examples

### 示例 1：端到端 Agent 运行 / End-to-End Agent Run (`podcast-copilot run`)

支持 **单文件**、**多文件（可选 `说话人=路径` 标记）** 以及 **文件夹自动扫描**（自动识别 `.wav` / `.m4a` / `.mp3` / `.flac` / `.aac` / `.ogg`）。

Supports **single files**, **multi-track files (with optional `speaker=path` hints)**, and **directory auto-scanning**.

```bash
# 1) 多轨对谈（指定说话人 + 节目档案）
#    Multi-track episode with speaker hints & a podcast profile
podcast-copilot run \
  小宇=./recordings/xiaoyu.mp3 \
  储储=./recordings/chuchu.m4a \
  --profile richang_chongqi \
  -m "请先对齐两条音轨，轻度降噪，再转写并生成 Audacity 的保留和删除标签"

# 2) 单轨音频（Agent 自动探测为单轨并跳过对齐）
#    Single-track episode (auto-skips align_tracks)
podcast-copilot run ./recordings/ep04_solo.wav \
  --profile solo \
  -m "标准降噪并标出设备试音、明显卡壳和重复表达"

# 3) 直接传入包含原始录音的文件夹
#    Pass a raw episode folder directly
podcast-copilot run ./recordings/ep04_raw/ \
  --profile conversation \
  -m "对齐、降噪并生成 Audacity 标签"
```

可选高级参数 / Useful optional flags:
- `--max-steps 25`：自定义最大 Agent 执行步数 / Override max tool-calling steps
- `--max-context-tokens 64000`：自定义上下文压缩预算 / Override context compaction budget
- `--workspace-root ./my_workspace`：指定产物输出根目录 / Override workspace root directory

---

### 示例 2：节目档案管理与 RSS 同步 / Podcast Profile Management (`podcast-copilot profile`)

```bash
# 查看已保存的节目档案与内置模板 / List user profiles & built-in templates
podcast-copilot profile list

# 查看某个档案的摘要规则 / Inspect a profile's rules
podcast-copilot profile show richang_chongqi

# 从播客 RSS 链接或主页（小宇宙 / Apple Podcasts 等）自动生成档案
# Initialize a profile directly from an RSS feed or podcast webpage URL
podcast-copilot profile init \
  --from-url "https://example.com/podcast/rss.xml" \
  --name my_show

# 基于内置模板复制创建新档案 / Create a new profile from a built-in template
podcast-copilot profile init --template conversation --name friday_chat

# 增量同步外部最新元数据（自动保护 YAML 中 locked_fields 列表下的人工偏好）
# Incrementally sync metadata from RSS/webpage while preserving locked_fields
podcast-copilot profile sync my_show
```

---

### 示例 3：无 API 密钥快速试跑 & 单工具调试 / Local Demo Audio & Direct Tool Debugging (`podcast-copilot tools`)

无需真实录音，可先生成内置合成音频样例，单独调试各个音频处理工具：

You can generate synthetic demo audio locally and invoke any individual tool directly for debugging:

```bash
# 生成测试样例（单轨含底噪 + 双轨已知 +1.75s 偏移）
# Generate synthetic samples (noisy single-track + dual-track with known +1.75s offset)
python scripts/generate_demo_audio.py

# 1. 探测轨道拓扑 / Inspect audio topology & metadata
podcast-copilot tools inspect ./demo_samples/multi_track/

# 2. 多轨对齐并生成预览混音 / Align multi-track audio & render preview mix
podcast-copilot tools align ./demo_samples/multi_track/ --max-offset 30

# 3. 非破坏性降噪与响度规范化 / Denoise & apply EBU R128 loudness normalization
podcast-copilot tools denoise ./demo_samples/single_track/solo_noisy.wav --level standard

# 4. 单独执行语音转写 / Run ASR transcription directly
podcast-copilot tools transcribe ./demo_samples/multi_track/ --mode mixed --language zh

# 5. 基于已有 transcript.json 直接重新生成 Audacity 标签 / Regenerate labels from an existing transcript
podcast-copilot tools labels ./workspace/<episode_id>/artifacts/transcript.json \
  --profile richang_chongqi \
  -m "严格保留自然笑声，删除口误和试音"
```

---

### 示例 4：输出产物与导入 Audacity / Deliverables & Importing into Audacity

一次完整的双轨运行结束后，会在 `workspace/<episode_id>/artifacts/` 下产出如下文件：

A completed dual-track run produces the following artifacts inside `workspace/<episode_id>/artifacts/`:

```text
workspace/ep_20261220_063222_47a5ce/
├── input/manifest.json                          # 原始音轨只读清单与 SHA-256 / Read-only manifest & hashes
├── logs/trace.jsonl                             # 完整 ReAct 工具调用轨迹 / Full execution trace
└── artifacts/
    ├── inspect_report.json                      # 轨道探测报告 / Audio inspection report
    ├── align_report.json                        # 对齐偏移量与置信度 / Offset & confidence report
    ├── aligned/
    │   ├── xiaoyu_5min_aligned.wav              # 对齐后的音轨 A / Aligned track A
    │   ├── chuchu_5min_aligned.wav              # 对齐后的音轨 B / Aligned track B
    │   └── aligned_preview_mix.wav              # 对齐试听混音 / Preview mix WAV
    ├── denoised/
    │   ├── xiaoyu_5min_aligned_denoised.wav     # 降噪 + 响度规范后音轨 A / Denoised track A
    │   └── chuchu_5min_aligned_denoised.wav     # 降噪 + 响度规范后音轨 B / Denoised track B
    ├── transcript.json                          # 结构化带时间戳逐字稿 / Structured timestamped transcript
    ├── transcript.txt                           # 人类可读逐字稿 / Human-readable transcript
    ├── audacity_labels.txt                      # Audacity 标签文件（Tab 分隔）/ Audacity label track (TSV)
    ├── edl.json                                 # 结构化剪辑决策表 / Structured Edit Decision List
    └── run_summary.json                         # 本次运行汇总报告 / Final run summary JSON
```

**`audacity_labels.txt` 实际输出示例 / Sample `audacity_labels.txt` Output:**

```text
0.000	0.580	[KEEP] 正常节目内容保留
0.580	1.540	[DEL] 开始信号，非节目内容
1.540	55.000	[KEEP] 默契接话完成句子
55.000	58.680	[DEL] 耳机掉落打断
58.680	60.980	[KEEP] 正常节目内容保留
60.980	62.660	[DEL] 设备干扰未完成
62.820	77.920	[DEL] 设备调整闲聊
77.920	78.380	[KEEP] 正常节目内容保留
78.380	81.680	[DEL] 零碎喝水停顿
81.680	305.910	[KEEP] 提问生动有画面感; 金句表达真实观点; 抢话质疑互动有趣
```

**在 Audacity 中打开与审听 / How to Import into Audacity:**

1. 打开 Audacity，拖入 `artifacts/denoised/` 下处理好的音轨（或 `aligned_preview_mix.wav`）。
   Open Audacity and drag in the processed tracks from `artifacts/denoised/` (or `aligned_preview_mix.wav`).
2. 点击菜单 **文件 → 导入 → 标签...**（**File → Import → Labels...**），选择 `artifacts/audacity_labels.txt`。
   Click **File → Import → Labels...** and select `artifacts/audacity_labels.txt`.
3. 在时间轴上直接对照 `[KEEP]` / `[DEL]` 区间试听、微调并完成最终剪辑导出。
   Review `[KEEP]` / `[DEL]` regions directly on the timeline, tweak as needed, and export your final cut.

---

## 开发与测试 / Development & Testing

```bash
# 运行全部单元测试与合成音频测试 / Run the full test suite
pytest

# 代码风格与静态检查 / Run linter checks
ruff check src tests
```

---

## 路线图 / Roadmap

详细规划与任务追踪见 [`plan/PLAN.md`](plan/PLAN.md) 与 [`plan/TASKS.md`](plan/TASKS.md)。

See [`plan/PLAN.md`](plan/PLAN.md) and [`plan/TASKS.md`](plan/TASKS.md) for detailed architecture notes and task tracking.

- [x] **Phase 1 (V0.1) — CLI 独立 Agent 与音频标注闭环 / Standalone CLI Agent & Audacity Labeling Loop**
  - 单/多轨探测、双策略多轨对齐、FFmpeg 降噪与响度规范化、多后端 ASR、分段内容分析、Audacity 标签导出、RSS/网页节目档案同步、两阶段上下文压缩与全链路 Trace 日志。
- [ ] **Phase 2 (V0.2) — 飞书机器人接入 / Feishu Bot Integration**
  - 基于 WebSocket 长连接的零公网域名部署、飞书内附件触发、阶段进度卡片推送与标签文件自动回传。
- [ ] **Phase 3 (V0.3) — 剪辑记忆系统与 EDL 自动化渲染 / Preference Memory & Automated EDL Rendering**
  - 回传人工修改后的 Audacity 标签做 Diff 学习节目长期品味；支持 `render_edl` 平滑 crossfade 粗剪导出、`evaluate_audio` 质检与 Shownotes 生成。
- [ ] **Phase 4 (V1.0+) — 生态开放与可选工作台 / Ecosystem & Optional Workbench**
  - 封装 `SKILL.md` / MCP Server、插件化接入 DeepFilterNet 本地去噪/去串音引擎、按需探索轻量本地 Web 审听界面。
