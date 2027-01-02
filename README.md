# NioXS (Nio Axis)

<p align="center">
  <strong>Native Rust Edge AI Runtime, Multi-Pod Coding Suite &amp; Local HTTP/WebSocket Gateway</strong>
</p>

<p align="center">
  <a href="https://www.npmjs.com/package/@nio-labs/nio-xs"><img src="https://img.shields.io/npm/v/@nio-labs/nio-xs.svg?style=flat-square" alt="npm version"></a>
  <a href="https://github.com/nio-labs/nio-xs/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/nio-labs/nio-xs/ci.yml?branch=main&style=flat-square&label=CI" alt="CI Status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License: MIT"></a>
</p>

> **AXIS = AI + XS**: NioXS is a high-performance, edge-first coding companion built in native Rust. It embeds dedicated task-specialized Micro Learning Models (MicroLMs) running directly on your CPU, alongside an OpenAI-compatible gateway (`:7460`) for coding agents like Aider, Cursor, Cline, and OpenCode.

```
┌────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                                 THE NIOXS EDGE RUNTIME                                                 │
└───────────────────────────────────────────────────────────┬────────────────────────────────────────────────────────────┘
                                                            │
             ┌──────────────────────────────┬───────────────┴──────────────┬──────────────────────────────┐
             ▼                              ▼                              ▼                              ▼
   🐋 Orca (XXS–Omni/Pack)        🦡 Mink (XS/S/1.5B/Pro-3B)     🦉 Owl (XS / 0.5B)            🦏 Rhino (Flash/1.7B/Max 4B)
   Sovereign Pod Fleet            Self-Healing Adaptive Herd     Ultra-Light Edge Triage        Parallel Lead + Think
   • 85.37–92.07% HumanEval       • 10.37–75.61% HumanEval       • Fast Sub-100 MB Edge Tier    • Dual-Model Synthesis
   • Dynamic Pod Routing          • /teach + 4-Tool Loop         • Works with nioxs & nioxxs    • Flash / Pro / Max (4B)
   • --verify Self-Repair         • Mink Pro 3B Dense Coder      • Quick Q&A & Drafts           • Streaming CLI + Gateway
   • ~333–1,839 MB Peak RAM       • Mink XS / S / 1.5B / 3B        • Low-RAM Containers           • CPU & GPU Acceleration
```

---

## ⚡ 1-Minute Quick Start

### 1. Instant Run via Cargo / Release Binary
```bash
# Orca Sovereign Pod Fleet (Orca XXS / XS / S / Nano / Mini / Omni / Pack) with --verify self-repair
nioxs orca-xs "what is nodejs?"
nioxs orca-s --verify "Write a Python function fib(n) with assert fib(6) == 8"
nioxs orca-nano --verify "Write a Python function fib(n) with assert fib(6) == 8"
nioxs orca-mini --verify "Implement an SPSC lock-free ring buffer in Python with tests"
nioxs orca-pack --verify "Implement a lock-free ring buffer in Python with tests"

# Mink Self-Healing & Adaptive Coding Herd (Mink XS / S / 1.5B / Pro 3B)
nioxs mink-xs "our deploy server is 10.0.4.22"
nioxs mink-s --verify "write me a rust func to sum a slice"
nioxs mink --tools "read Cargo.toml and tell me the package name"
nioxs mink-pro-3b "Implement an SPSC lock-free bounded ring buffer in Rust"

# Owl Ultra-Light Edge Fleet (Owl XS / Owl 0.5B)
nioxs owl-xs "Summarize this release note in two bullets"
nioxs owl "Draft a concise incident postmortem template"

# Rhino Parallel Reasoning & Lead Fleet (Rhino Flash / 1.7B / Pro / Max 4B)
nioxs rhino-flash "Compare epoll and io_uring architecture under high concurrency"
nioxs rhino "Architect a zero-downtime PostgreSQL schema migration"
nioxs rhino-max "Diagnose subtle memory leak in tokio broadcast subscriber queue"

# Pull verified weights for any model
nioxs pull orca-xs
nioxs pull orca-s
nioxs pull orca-nano
nioxs pull orca-mini
nioxs pull mink-xs
nioxs pull mink-s
nioxs pull mink
nioxs pull owl
nioxs pull rhino

# Enforce Hardware GPU Acceleration (Intel Arc / NVIDIA CUDA / Metal)
nioxs rhino --device gpu -n 1024 "Design a distributed raft consensus state machine"
nioxs mink-pro-3b --device gpu -n 2048 "Implement an io_uring completion queue poller in Rust"

# Start the OpenAI-Compatible Local HTTP (:7460/v1) & WebSocket CLI (/ws/cli) Gateway
nioxs serve
```

### 2. Universal Install Script (Linux, macOS, WSL)
```bash
curl -fsSL https://raw.githubusercontent.com/nio-labs/nio-xs/main/install.sh | bash
```

### 3. Native Windows (PowerShell)
```powershell
irm https://raw.githubusercontent.com/nio-labs/nio-xs/main/install.ps1 | iex
```

---

## ⚖️ When to Use `nioxs` vs. `nioxxs`

`nio-xs` ships two native runtimes: **`nioxs`** (Rust, full-featured coding & gateway runtime) and **`nioxxs`** (Zig, ultra-lightweight `< 80 MB` Peak RSS edge binary in [`crates/xxs-zig`](crates/xxs-zig)).

| Dimension | `nioxs` (Rust Runtime) | `nioxxs` (Zig Ultra-Light Runtime) |
| :--- | :--- | :--- |
| **Peak RAM (`RSS`)** | `~200 MB – 1.8+ GB` depending on tier | **`70.7 – 78.9 MB`** (`< 80 MB` always, 1 pod loaded at a time) |
| **Target Hardware** | Laptops, desktops, workstations, Raspberry Pi 4/5 (`2 GB+` RAM) | **Very small devices** (Raspberry Pi Zero, `256–512 MB` RAM IoT boards, containers) |
| **Model Fleets** | `Orca (XXS–Omni/Pack)`, `Mink (XS/S/1.5B/Pro-3B)`, `Owl (XS/0.5B)`, `Rhino (Flash/1.7B/Max 4B)` | **`Orca XXS` (`15L Q4_K_M`, 6 pods, `~386 MiB` disk)** + `orca-xs` / `owl` / `mink` |
| **Execution Mode** | Multi-round `--verify` self-repair, `--tools`, OpenAI gateway (`:7460`), GPU burst | **Sequential 1-pod-at-a-time** (`lead` → `reasoner` → `general` or direct Action pod) |
| **Best For** | Multi-file coding, Python/Rust/SQL synthesis, HumanEval/MBPP tasks, IDE agent gateway | **Small decisions, simple Q&A, plain-English explanations, grammar/email edits, quick CLI/Git commands** |
| **Not For** | Sub-100 MB RAM micro-devices | Heavy coding/SQL, long-context PDFs/logs (`max_length=320`), simultaneous multi-pod loading |

**Rule of thumb:**
- Use **`nioxs`** when you have `512 MB–2 GB+` RAM or need **code generation, `--verify` self-repair, or the `:7460` API server**.
- Use **`nioxxs`** when you need **strict `< 80 MB` Peak RSS** on tiny edge hardware for **everyday Q&A, small decisions, writing cleanup, and quick shell/ops help**:
  ```bash
  nioxxs orca-xxs "Should I use SQLite or PostgreSQL for a small local app? Give pros and cons."
  nioxxs orca-xxs "How do I find all .log files larger than 50MB in /var/log?"
  ```

**Common `Orca XXS` (`nioxxs`) Use Cases:**
- **Raspberry Pi Zero & `256–512 MB` IoT Boards:** Offline Linux/Git/Docker command helper (`ops-cli`) and troubleshooting checklists (`reasoner`) without OOM.
- **Air-Gapped / Travel Laptops:** Fast everyday Q&A (`general`) and plain-English concept explanations (`explain-docs`) with zero internet.
- **Tiny Containers & Sidecars:** `< 80 MB` Peak RSS helper (`~386 MiB` disk) for small decision pros/cons (`reasoner`), grammar/tone cleanup (`writing-edit`), and drafting short messages.
- **Legacy Low-RAM Machines:** `~1.0–2.5s` CPU responses on hardware that cannot fit `0.5B`–`1.5B` models.

---

## ⚡ The Production Model Fleet

| Model | Parameters | Role | Disk Format | Net Model RAM | Process Peak (`VmHWM`) | Speed (CPU) | Cognitive Mode |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Owl XS** | **135M** | Ultra-Light Edge Assistant | `Q4_K_M` | **< 100 MB** | **< 180 MB** | ~40+ w/s | Fast Edge Q&A & Drafts |
| **Owl** | **0.5B** | Compact Edge Generalist | `Q4_K_M` | **~380 MB** | **~580 MB** | ~20 w/s | Concise Synthesis & Triage |
| **Orca XS** | **23×135M** | Edge Micro-Pod Fleet (Web Scout + Guard) | **~2.3 GB** (`23×101 MB`) | **~101 MB** | **~333 MB** | ~40+ w/s | **14.63% HumanEval / 26.0% MBPP** |
| **Orca S** | **135M + 0.5B×13** | Fast 135M Lead + 0.5B Nano Pods | **~5.0 GB** | **~380 MB** | **~582 MB** | ~20 w/s | **72.56% HumanEval / 74.0% MBPP** |
| **Orca Nano** | **0.5B×13** | Sovereign Micro-Pod Fleet | **~4.9 GB** (`13×380 MB Q4_K_M`) | **~380 MB** | **~582 MB** | ~20 w/s | **85.37% HumanEval / 84.0% MBPP** |
| **Orca Mini** | **1.5B×13** | Sovereign Mini-Pod Fleet | **~12.2 GB** (`13×941 MB Q4_K_M`) | **~941 MB** | **~1,839 MB** | 8–10 w/s | **86.59% HumanEval / 87.0% MBPP** |
| **Orca Omni** | **0.5B + 1.5B** | Hybrid Fast-Pass + Escalation Fleet | **~17.1 GB** (`Nano + Mini Q4_K_M`) | **~380–941 MB** | **~582–1,839 MB** | 8–20 w/s | **92.07% HumanEval / 89.0% MBPP** |
| **Mink XS** | **2×135M** | Chat-First Edge Companion (`/teach`) | **202 MB** (`2×101 MB`) | **~101 MB** | **~334 MB** | ~40+ w/s | **10.37% HumanEval / 26.0% MBPP** |
| **Mink S** | **0.5B** | Small Self-Healing Coder (`IQ3_XXS`) | **319 MB** (`IQ3_XXS`) | **319 MB** | **624.1 MB** | ~15–25 w/s | **67.68% HumanEval / 70.0% MBPP** |
| **Mink** | **0.5B + 1.5B** | Self-Healing Herd + 4-Tool Loop | **1.32 GB** (`380 + 941 MB`) | **~380–941 MB** | **~1,839–1,879 MB** | 8–20 w/s | **75.61% HumanEval / 79.0% MBPP** |
| **Mink Pro 3B** | **3.0B** | Dense Coding & Refactoring Specialist | `Q4_K_M` | **~1.9 GB** | **~2.2 GB** | 8–15 w/s | Dense Production Code |
| **Rhino Flash** | **0.6B–0.8B** | Fast Parallel Lead + Think | `Q4_K_M` | **~500 MB** | **~800 MB** | ~15–25 w/s | Fast Dual-Model Reasoning |
| **Rhino** | **2×1.7B** | Parallel Lead + Think Synthesis | `Q4_K_M` | **~1.1 GB** | **~2.1 GB** | 8–14 w/s | High-Accuracy Reasoning (`rhino` / `rhino-pro`) |
| **Rhino Max** | **4.0B** | Heavyweight Local Reasoning Tier | `Q4_K_M` | **~2.5 GB** | **~3.2 GB** | 4–8 w/s | Deep Architecture & Analysis (`rhino-max` / `rhino-pro-max`) |

---

## 🐋 Orca: Sovereign Pod Fleet (`Orca XS`, `Orca S`, `Orca Nano`, `Orca Mini`, `Orca Omni` & `Orca Pack`)

Orca replaces single-model bottlenecks with a **13-pod specialist fleet** (`1× Lead + 6× Action Pods + 6× Reasoner Pods`) routed dynamically via `pod_manifest.json` and backed by bounded `--verify` error-guided self-repair. See [**Nio Orca**](https://github.com/nio-labs/nio-orca) and [**Nio Tiny**](https://github.com/nio-labs/nio-tiny) for full fleet pages.

### Ranked Benchmark Leaderboard (Sorted by HumanEval)

| Rank | Model / Fleet | Active Params | Pods & Total Size | HumanEval (`164`) | MBPP (`100`) | Host RAM (`VmHWM`) | CPU Speed |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | `Qwen2.5-Coder-32B-Instruct` (`FP16`, Pass@1)* | `32.5B` | `1` pod | `92.70%` | `90.2%` | — | — |
| **2** | `OpenAI o1` (Frontier, Pass@1)* | Frontier | Cloud API | `92.40%` | — | — | — |
| **3** | **`Orca Omni`** (`orca-omni-0.5b-1.5b-26b`) | **`0.5B / 1.5B`** | **`26 pods / 26.0B`** (`~17.1 GB`: `Nano + Mini`) | **`92.07%`** (`151/164`) | **`89.0%`** (`89/100`) | **`~582–1,839 MB`** | **`8–20 w/s`** |
| **4** | `Claude 3.5 Sonnet` (Frontier, Pass@1)* | Frontier | Cloud API | `92.00%` | `91.0%` | — | — |
| **5** | `DeepSeek-V3` (`671B` MoE, Pass@1)* | `37B` | Cloud / cluster | `91.60%` | `75.4%` | — | — |
| **6** | `GPT-4o` (Frontier, Pass@1)* | Frontier | Cloud API | `90.20%` | `87.2%` | — | — |
| **7** | `Qwen2.5-Coder-14B-Instruct` (`FP16`, Pass@1)* | `14.7B` | `1` pod | `89.60%` | `87.2%` | — | — |
| **8** | **`Orca Pack`** (`top-4` `0.5B` Pods + `1.5B` Lead) | **`0.5B / 1.5B`** | `4×0.5B + 1.5B` | **`89.02%`** (`146/164`) | **`70.0%`** (`70/100`) | — | — |
| **9** | `Llama-3.1-405B-Instruct` (Pass@1)* | `405B` | Cloud / cluster | `89.00%` | `88.6%` | — | — |
| **10** | **`Orca Mini`** (`orca-mini-1.5b-19.5b`) | **`1.5B`** | **`13 pods / 19.5B`** (`~12.2 GB`, `941 MB/pod`) | **`86.59%`** (`142/164`) | **`87.0%`** (`87/100`) | **`~1,839 MB`** | **`8–10 w/s`** |
| **11** | **`Orca Nano`** (`orca-nano-0.5b-6.5b`) | **`0.5B`** | **`13 pods / 6.5B`** (`~4.9 GB`, `380 MB/pod`) | **`85.37%`** (`140/164`) | **`84.0%`** (`84/100`) | **`~582 MB`** | **`~20 w/s`** |
| **12** | Stock `Qwen2.5-Coder-7B` (`INT4`) | `7.0B` | `1` pod | `84.15%` (`138/164`) | `84.0%` (`84/100`) | — | — |
| **13** | Stock `Qwen2.5-Coder-3B` (`FP16`) | `3.0B` | `1` pod | `81.10%` (`133/164`) | `74.0%` (`74/100`) | — | — |
| **14** | Stock `Qwen2.5-Coder-3B` (`INT4`) | `3.0B` | `1` pod | `79.27%` (`130/164`) | `73.0%` (`73/100`) | — | — |
| **15** | **`Orca S`** (`135M Lead + 0.5B Pods`) | **`135M / 0.5B`** | `135M + 13×0.5B` (`~5.0 GB`) | **`72.56%`** (`119/164`) | **`74.0%`** (`74/100`) | **`~582 MB`** | **`~20 w/s`** |
| **16** | **`Orca XS`** (`23× 135M`, 16-round) | **`135M`** | **`23 pods / 3.11B`** (`~2.3 GB`, `101 MB/pod`) | **`14.63%`** (`24/164`) | **`26.0%`** (`26/100`) | **`~333 MB`** | **`~40+ w/s`** |

*(**Methodology:** Full `openai/openai_humaneval` `164` + `mbpp` sanitized `100` in isolated `5s`-timeout Python subprocesses. `3B`/`7B INT4` ran in the same multi-round harness; \*`Qwen2.5-Coder-14B` `FP16` is the published single-shot Pass@1 baseline from `arXiv:2409.12186`. Orca tiers use the same error-guided + fresh-restart `--verify` loop built into `nioxs`; host `VmHWM` and CPU speed were measured on `i7-10610U` with `Q4_K_M.gguf`.)*

### Usage & CLI Management
```bash
# Pull Orca XS (135M×23), Orca S (135M Lead + 0.5B Pods), Nano, Mini, or Omni
nioxs pull orca-xs
nioxs pull orca-s
nioxs pull orca-nano
nioxs pull orca-mini
nioxs pull orca-omni

# Run with automatic pod routing & bounded --verify self-repair
nioxs orca-xs "what is nodejs?"
nioxs orca-s --verify "Write a Python function fib(n) with assert fib(6) == 8"
nioxs orca-nano --verify "Write a Python function fib(n) with assert fib(6) == 8"
nioxs orca-mini --verify "Implement a persistent B-tree node split in Python with tests"
nioxs orca-omni --verify "Implement a lock-free ring buffer in Python with tests"
nioxs orca-pack --verify "Implement a lock-free ring buffer in Python with tests"
```

---

## 🦡 Mink: Self-Healing & Adaptive Coding Herd (`Mink XS`, `Mink S` & `Mink`)

[**Nio Mink**](https://github.com/nio-labs/nio-mink) (`vMicroLM-Growth`) pairs a fast Scout, a coding Builder, a bounded **4-tool loop** (`web_search`, `web_fetch`, `read_file`, `run_python`), persistent `/teach` episodic memory (`~/.nioxs/mink_memory.jsonl`), and behavioral **Wave 1 LoRA hot-swapping**:

| Tier | Command | Architecture | Disk Size | HumanEval (`164`) | MBPP (`100`) | Peak RAM (`VmHWM`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`Mink XS`** | `nioxs mink-xs` | `2 × 135M` (`SmolLM2-135M` chat-first + light helpers) | `202 MB` | `10.37%` (`17/164`) | `26.0%` (`26/100`) | `~334 MB` |
| **`Mink S`** | `nioxs mink-s` | `0.5B IQ3_XXS` Reflex + `0.5B` Wave 1 LoRAs | `319 MB` | **`67.68%`** (`111/164`) | **`70.0%`** (`70/100`) | **`624.1 MB`** |
| **`Mink`** | `nioxs mink` | `0.5B` Scout + `1.5B` Builder + `1.5B` Wave 1 LoRAs | `1.32 GB` | **`75.61%`** (`124/164`) | **`79.0%`** (`79/100`) | **`~1,839–1,879 MB`** |

```bash
nioxs pull mink-xs && nioxs mink-xs "our deploy server => 10.0.4.22"
nioxs pull mink-s  && nioxs mink-s --verify "write me a rust func to sum a slice"
nioxs pull mink    && nioxs mink --tools "read Cargo.toml and tell me the package name"
```

---

## 🧬 Production Fleet Architecture: Orca, Mink, Owl & Rhino

NioXS organizes local inference across four production model families exposed identically via the CLI (`nioxs <model>`) and the local `nioxs serve` gateway (`/v1/models`):

| Family | Role | Available Models | Highlight |
| :--- | :--- | :--- | :--- |
| **Orca** | Dynamic Specialist Pod Fleet & Self-Repair | `orca-xxs`, `orca-xs`, `orca-s`, `orca-nano`, `orca-mini`, `orca-omni`, `orca-packs` | `14.63%–92.07%` HumanEval, `--verify` loop |
| **Mink** | Self-Healing Herd + Dense Coder | `mink-xxs`, `mink-xs`, `mink-s`, `mink-1.5b`, `mink-pro-3b` | `10.37%–75.61%` HumanEval, `/teach` + 4-tool loop |
| **Owl** | Ultra-Light Edge Generalist | `owl-xs`, `owl` | Fast CPU & `nioxxs` edge triage |
| **Rhino** | Parallel Lead + Think Reasoning | `rhino-flash`, `rhino-pro-flash`, `rhino`, `rhino-pro`, `rhino-max`, `rhino-pro-max` | Dual-model synthesis up to 4B |

---

## ⚡ Hardware Acceleration & Device Dispatcher (`--device auto|cpu|gpu`)

NioXS features an intelligent hardware capability dispatcher that probes the host environment for GPU acceleration (Intel Arc, NVIDIA CUDA, Apple Metal, Vulkan) while preserving pure-CPU execution on resource-constrained edge nodes.

```bash
# Auto-detect available GPU or default to pure-CPU
nioxs rhino "Explain zero-copy networking"

# Force hardware GPU acceleration
nioxs rhino --device gpu "Explain zero-copy networking"

# Force pure-CPU mode
nioxs mink --device cpu "Explain zero-copy networking"

# Configure token generation budget
nioxs rhino -d gpu -n 2048 "Design a distributed consensus engine"
```

---

## 🌐 Local HTTP & WebSocket Gateway (`nioxs serve`)

`nioxs serve` starts both an OpenAI-compatible HTTP API and a WebSocket CLI bridge on `127.0.0.1:7460`:

- **OpenAI HTTP API:** `http://127.0.0.1:7460/v1` (`/v1/models`, `/v1/chat/completions`)
- **WebSocket CLI Bridge:** `ws://127.0.0.1:7460/ws/cli` (streams live stderr status lines and stdout tokens from `nioxs` runs to web clients)

```bash
# Start on default loopback (127.0.0.1:7460)
nioxs serve

# Expose on LAN with Bearer token protection
NIOXS_LISTEN=0.0.0.0:7460 NIOXS_API_TOKEN=your-secret nioxs serve
```

---

## 🔌 One-Click Agent Setup (`nioxs init`)

NioXS acts as a private, local OpenAI gateway (`http://127.0.0.1:7460/v1`). Automatically configure coding agents:

```bash
# Auto-configure all detected agents in the current project
nioxs init

# Or target specific agents
nioxs init --aider       # Writes .aider.conf.yml
nioxs init --cline       # Writes cline_mcp_settings.json
nioxs init --opencode    # Writes opencode.json
nioxs init --cursor      # Configures custom endpoint
```

---

## 🎯 Model Pull & Artifact Verification

Pull and verify model weights directly from the official model registry:
```bash
# Pull individual production model weights
nioxs pull orca-nano
nioxs pull mink
nioxs pull owl
nioxs pull rhino

# Pull all production weights
nioxs pull all
```

---

## 🛡️ License & Privacy

- **Engine & Runtime (`nio-xs`):** 100% Open Source under the permissive [**MIT License**](LICENSE).
- **Models & Weights (`nio-xs-models`, `nio-orca`, `nio-mink`, `nio-tiny`):** Licensed under **Business Source License 1.1 (`BSL 1.1`)**.
- **Model Distribution:** Standard 32-byte SIMD block-aligned GGUF (`IQ3_XXS` / `Q4_0` / `Q4_K_M`).
- **Privacy First:** 100% local in-process inference. Zero data telemetry, zero cloud token fees.
- **Documentation UI:** Built with [**Oniya UI**](https://github.com/oniya-labs/oniya-ui) ([`@oniya-labs/ui`](https://www.npmjs.com/package/@oniya-labs/ui)).
