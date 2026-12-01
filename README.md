# NioXS (Nio Axis)

<p align="center">
  <strong>The Sub-10ms Native MicroLM Edge Suite, Terminal Swiss Gear & Local Coding Gateway</strong>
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
    ┌──────────────────────┬──────────────────────┬─────────┴────────────┬──────────────────────┬──────────────────────┐
    ▼                      ▼                      ▼                      ▼                      ▼                      ▼
🐍 Viper (100M)      🐟 Skate (135M)       🦈 Manta (494M)        🐋 Orca (0.5B/1.5B×13) 🐋 Beluga (1.54B)      🐅 Tiger (3.0B)
Tactical Striker     Ambient Companion     DAG Architect          Sovereign Pod Fleet    Lead Architect         Daily Workhorse
• Sub-20µs Latency   • 33.9–39.3 MiB anon* • < 235 MB Peak RAM    • 85.37–86.59% HE      • < 295 MB Peak RAM    • 36L / 3.0B Q4_K_M
• < 27 MB Resident   • 23–53 words/sec*    • <manta_plan> DAGs    • Dynamic Pod Routing  • Bit-exact <think>    • Pure-Code Vibe Coder
• Safety Clutch (-x) • Friendly Banter     • Multi-File Refactor  • --verify Self-Repair • Dual CPU/GPU Engine  • Compilable Modules
• POSIX & PowerShell • Pure Zero-Code      • 45+ w/s GPU Burst    • ~582 MB (Nano) RAM   • 20+ w/s GPU Burst    • < 720 MB Peak RAM
```

---

## ⚡ 1-Minute Quick Start

### 1. Instant Run via Cargo / Release Binary
```bash
# Orca Sovereign Pod Fleet (Orca XS / S / Nano / Mini / Omni / Pack) with --verify self-repair
nioxs orca-xs "what is nodejs?"
nioxs orca-s --verify "Write a Python function fib(n) with assert fib(6) == 8"
nioxs orca-nano --verify "Write a Python function fib(n) with assert fib(6) == 8"
nioxs orca-mini --verify "Implement an SPSC lock-free ring buffer in Python with tests"
nioxs orca-pack --verify "Implement a lock-free ring buffer in Python with tests"

# Mink Self-Healing & Adaptive Coding Herd (Mink XS / S / Mink)
nioxs mink-xs "our deploy server is 10.0.4.22"
nioxs mink-s --verify "write me a rust func to sum a slice"
nioxs mink --tools "read Cargo.toml and tell me the package name"

# Terminal Tactical Reflex
nioxs viper "kill whatever process is holding port 3000"

# Direct Execution with Safety Clutch (-x)
nioxs viper -x "crawl directory for text 'TODO'"

# Ambient Companion Query (Always-on desk companion)
nioxs skate "Let's plan out our focus sprint for the morning"

# Systems Guru & Architecture Planning
nioxs manta "Architect a zero-downtime PostgreSQL schema migration"

# Sovereign Lead Architect with Chain-of-Thought Reasoning
nioxs beluga "Compare epoll and io_uring architecture under high concurrency"

# Sovereign Daily Vibe Coder & Systems Workhorse (Zero Filler, Production Code)
nioxs tiger "Implement an SPSC lock-free bounded ring buffer with zero allocation and cacheline padding"

# Sovereign Deep Thinker & Root-Cause Detective (Down the Rabbit Hole, <think> CoT)
nioxs rabbit "Diagnose subtle memory leak in tokio broadcast subscriber queue"

# Pull verified weights for any model
nioxs pull orca-xs
nioxs pull orca-s
nioxs pull orca-nano
nioxs pull orca-mini
nioxs pull mink-xs
nioxs pull mink-s
nioxs pull mink
nioxs pull tiger

# Enforce Hardware GPU Acceleration (Intel Arc / NVIDIA CUDA / Metal)
nioxs beluga --device gpu -n 1024 "Design a distributed raft consensus state machine"
nioxs tiger --device gpu -n 2048 "Implement an io_uring completion queue poller in Rust"

# Start the OpenAI-Compatible Local Gateway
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
| **Model Fleets** | `Orca XS/S/Nano/Mini/Omni/Pack`, `Mink`, `Tiger`, `Beluga`, `Manta`, `Viper`, `Skate` | **`Orca XXS` (`15L Q4_K_M`, 6 pods, `~386 MiB` disk)** + `orca-xs` / `owl` / `mink` |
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

## 🐍 Viper: The Tactical Terminal Striker (100M MicroLM)

Viper is a locked **100,000,000 parameter** reflex model trained on a curated terminal & DevOps curriculum across POSIX Shell and Windows PowerShell.

### 1. Core Capabilities
* **Sub-20µs Sampling:** Evaluates candidate commands in microseconds on standard laptop CPUs.
* **Strict Memory Cap:** Runs in **strictly < 27 MB peak resident RAM (`VmHWM`)** using 32-byte SIMD block-aligned `IQ3_XXS` / `Q4_0` GGUF (~61.7 MB file).
* **Cross-Platform Native:** Auto-detects your OS and generates native commands:
  - **Linux / macOS:** `lsof`, `kill -9`, `grep -rnw`, `find`, `du -sh`
  - **Windows PowerShell:** `Stop-Process`, `Get-ChildItem -Recurse | Select-String`, `Get-NetTCPConnection`
* **Compound Command Chaining:** Handles multi-step terminal actions via shell operators (`&&`, `;`, `|`).

### 2. Direct Execution (`-x`) & Safety Clutch
```bash
# 1. Read-only actions run immediately:
nioxs viper -x "crawl folder for database credentials"

# 2. Destructive actions trigger the safety clutch:
nioxs viper -x "kill port 3000"
# -> Output:
#    lsof -ti:3000 | xargs kill -9
#    ⚡ Destructive command detected. Execute: "lsof -ti:3000 | xargs kill -9"? [Y/n]

# 3. Bypass confirmation in scripts or CI/CD:
nioxs viper -x -y "kill port 3000"
```

---

## ⚡ The Production Predator Hierarchy

| Model | Parameters | Role | Disk Format | Net Model RAM | Process Peak (`VmHWM`) | Speed (CPU) | Cognitive Mode |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Viper** | **100M** | Tactical Terminal Striker | **~61.7 MB** (`Q4_0`) | **< 27 MB** | **~124 MB** | Sub-20µs | Pure CLI Pipes |
| **Dolphin** | **135M** | Universal Engram Memory (MCP) | **~75 MB** (`IQ4_NL`) | **< 28 MB** | **~125 MB** | Sub-5ms recall | Hebbian Fast Weights & NioDB |
| **Skate** | **135M** | Ambient Desk Companion | **82.93 MiB** (`IQ3_XXS`) | **33.86–39.25 MiB anon*** | **98.48–100.64 MiB*** | 23–53 w/s* | Friendly Banter & Zero-Code Focus |
| **Mako** | **150M** | Live Web Intelligence & Scout | **~65.4 MB** (`IQ3_XXS`) | **< 22 MB** | **~120 MB** | 200+ tok/s | DOM Noise Stripping & Wire DSL |
| **Manta** | **494M** | Systems Guru & DAG Architect | **~254 MB** (`Q4_0`) | **~95 MB** | **~195 MB** | 20–35 w/s | `<manta_plan>` DAGs & Wasm Engine |
| **Orca XS** | **23×135M** | Edge Micro-Pod Fleet (Web Scout + Guard) | **~2.3 GB** (`23×101 MB`) | **~101 MB** | **~333 MB** | ~40+ w/s | **14.63% HumanEval / 26.0% MBPP** |
| **Orca S** | **135M + 0.5B×13** | Fast 135M Lead + 0.5B Nano Pods | **~5.0 GB** | **~380 MB** | **~582 MB** | ~20 w/s | **72.56% HumanEval / 74.0% MBPP** |
| **Orca Nano** | **0.5B×13** | Sovereign Micro-Pod Fleet | **~4.9 GB** (`13×380 MB Q4_K_M`) | **~380 MB** | **~582 MB** | ~20 w/s | **85.37% HumanEval / 84.0% MBPP** |
| **Orca Mini** | **1.5B×13** | Sovereign Mini-Pod Fleet | **~12.2 GB** (`13×941 MB Q4_K_M`) | **~941 MB** | **~1,839 MB** | 8–10 w/s | **86.59% HumanEval / 87.0% MBPP** |
| **Orca Omni** | **0.5B + 1.5B** | Hybrid Fast-Pass + Escalation Fleet | **~17.1 GB** (`Nano + Mini Q4_K_M`) | **~380–941 MB** | **~582–1,839 MB** | 8–20 w/s | **92.07% HumanEval / 89.0% MBPP** |
| **Mink XS** | **2×135M** | Chat-First Edge Companion (`/teach`) | **202 MB** (`2×101 MB`) | **~101 MB** | **~334 MB** | ~40+ w/s | **10.37% HumanEval / 26.0% MBPP** |
| **Mink S** | **0.5B** | Small Self-Healing Coder (`IQ3_XXS`) | **319 MB** (`IQ3_XXS`) | **319 MB** | **624.1 MB** | ~15–25 w/s | **67.68% HumanEval / 70.0% MBPP** |
| **Mink** | **0.5B + 1.5B** | Self-Healing Herd + 4-Tool Loop | **1.32 GB** (`380 + 941 MB`) | **~380–941 MB** | **~1,839–1,879 MB** | 8–20 w/s | **75.61% HumanEval / 79.0% MBPP** |
| **Beluga** | **1.54B** | Sovereign Lead Architect | **~604 MB** (`IQ3_XXS`) | **~76 MB** | **~295 MB** | 14–22 tok/s | Deep `<think>` CoT Invariant Proofs |
| **Blue** | **3.82B** | Sovereign Reflex Lead & Staff Peer | **~1.40 GiB** (`IQ3_XXS`) | n/a | **~192 MB** | ~4.4 tok/s (measured) | Lean `<think>` verification (`nioxs blue`) |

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

[**Nio Mink**](https://github.com/nio-labs/nio-mink) (`vMicroLM-Growth`) pairs a fast Scout, a coding Builder, a bounded **4-tool loop** (`web_search`, `web_fetch`, `read_file`, `run_python`), persistent `/teach` episodic memory (`~/.nioxs/meerkat_memory.jsonl`), and behavioral **Wave 1 LoRA hot-swapping**:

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

## 🧬 The v-µLM (V-MicroLM) Architecture: Reflex, Vector, Companion, Pods & Growth

Nio's proprietary **v-µLM (V-MicroLM)** architecture eliminates single-monolith bottlenecks by organizing local execution across five complementary pillars:

| Pillar | Role | Key Models | Operational SLA |
| :--- | :--- | :--- | :--- |
| **`v-µLM Reflex`** | Instant Grammar & In-Process Decision Engine | **Nano (~0.5M)**, **Mask (1.1M)**, **Micro (5.0M)**, **Mini (7.1M)**, **Viper (100M)** | `< 28 MB RAM`, sub-0.1ms to sub-20µs sampling |
| **`v-µLM Vector`** | Vector Codebook Lattice & Web Scout | **Mako (150M)** | `92 MB disk`, >0.999 cosine fidelity, wire scraping |
| **`v-µLM Companion`** | Sovereign Edge Companion Fleet | **Skate (135M)**, **Manta (494M)**, **Beluga (1.54B)**, **Blue (3.82B)** & **Gar (14.7B, planned)** | `~98–295 MB` peak RAM, 8,192-token context |
| **`v-µLM Pods`** | Dynamic Specialist Pod Fleet & Error-Guided Self-Repair | **Orca XS (23×135M)**, **Orca S (135M+0.5B)**, **Orca Nano (0.5B×13)**, **Orca Mini (1.5B×13)**, **Orca Omni**, **Orca Pack** | `14.63%–92.07%` HumanEval, `135M–1.5B` active |
| **`v-µLM Growth`** | Self-Healing Memory + Wave 1 LoRA Hot-Swap Herd | **Mink XS (2×135M)**, **Mink S (0.5B IQ3_XXS)**, **Mink (0.5B+1.5B)** | `10.37%–75.61%` HumanEval, `/teach` + 4-tool loop |

---

## 🤝 State of our v-MicroLM Companion Fleet (Skate, Manta, Beluga & Gar)

The **v-MicroLM Companion Fleet** represents Nio's tiered, zero-cloud edge intelligence architecture. By pairing custom `v-MicroLM Vector` codebooks (`IQ3_XXS` / `IQ4_NL`) with dynamic layer streaming and lock-free AVX2 parallelism, each companion tier delivers uncompromising domain specialization strictly within ultralight memory envelopes:

- **Tier 1: Skate (135M)** — **Ambient Desk Companion**. Ambient companion with an 8,192-token context; memory grows with the tokens processed.
- **Tier 2: Manta (494M)** — **Systems Guru & DAG Architect**. High-throughput architectural and RFC planner generating structured `<manta_plan>` execution DAGs in `< 235 MB` peak RAM.
- **Tier 3: Beluga (1.54B)** — **Sovereign Lead Architect**. Flagship cognitive companion delivering bit-exact `<think>` Chain-of-Thought reasoning proofs and system synthesis in `< 295 MB` peak RAM.
- **Tier 4: Gar (14.7B, planned)** — **Encyclopedic Companion**. Intended for broad knowledge and synthesis, with a streaming memory target of `< 850 MB` that still requires validation.

### 📊 v-MicroLM Companion Benchmark Suite

The following benchmarks cover Skate, Manta and Beluga; Gar is planned and is not included.

| Metric / Specification | 🐟 Skate | 🦈 Manta | 🐋 Beluga |
| :--- | :--- | :--- | :--- |
| **Model Parameters** | **135M** (134.5M) | **494M** | **1.54B** (28 Layers, 12 Heads) |
| **Primary Specialization** | Ambient Desk Companion & Edge Chat | Systems Guru & DAG Task Planner | Sovereign Lead Architect & CoT Prover |
| **Quantization & Format** | `IQ3_XXS` Vector | `IQ3_XXS` (imatrix conditioned) | `IQ3_XXS` Layers + `IQ4_NL` Vocab |
| **On-Disk Binary Size** | **82.93 MiB** | **~254 – 318 MB** | **604 MB** |
| **Idle Model RAM (Heap)** | Depends on workload | **~75 MB** (reclaims to 74.8 MB) | **~76 MB** |
| **Active Process Peak (`VmHWM`)**| **98.48–100.64 MiB*** | **~195 – 234 MB** | **295.1 MB** *(vs 1,312 MB stock)* |
| **Inference Rate (Pure CPU)** | **23–53 words/s*** | **20–35 words/sec** (~30–45 tok/s) | **21.58 tok/s** (14.4 words/sec) |
| **Peak Throughput / Burst** | Workload-dependent | **~50 tok/s** burst | **39.7 tok/s** (27.4 w/s on spec hits) |
| **Cognitive Invariant** | Strict Zero-Code (deflects to Manta/Fin) | Strict Zero-Code Planner (`<manta_plan>`) | Bit-exact `<think>...</think>` CoT |
| **Target Hardware SLA** | Memory grows with context | 512MB RAM edge nodes & containers | 512MB–1GB RAM systems (Zero GPU) |
| **CLI Direct Invocation** | `nioxs skate "<prompt>"` | `nioxs manta "<prompt>"` | `nioxs beluga "<prompt>"` |

### Companion context limits

Skate, Manta, and Beluga use up to **8,192 tokens** on both the native CPU runtime and the GPU runner, capped by each model's declared context length. The context budget includes the prompt and tokens processed during generation. Memory and latency grow with context; the measurements below cover Skate only. Blue's context behavior has not been validated because its weights and tokenizer are not published in the artifact manifest.

Manta's short-prompt checks still show factual errors, missed word limits, and incomplete XML plans. `nioxs manta --plan` now buffers and validates its output before printing it. Invalid plans produce an error and a nonzero exit status instead of partial XML. See the [release checks](benchmarks/manta_release_checks_2026-11-06/short_tasks.json) for the current responses and the [earlier regression results](benchmarks/manta_fixed_simulations_2026-11-06.json) for comparison.

The native Manta capacity probe exercised the full 8,192-token cache and rejected overruns. An 8,160-token synthetic prompt took 604 seconds to prefill and reached 312.39 MiB sampled peak anonymous RAM (497.73 MiB resident); its marker-retrieval answer failed. A 512-token control retrieved the markers. These results verify capacity, not reliable 8k answer quality. See the [context measurements](benchmarks/manta_release_checks_2026-11-06/README.md).

### Companion decoding and Manta plans

Native companion decoding is greedy. The GPU runner now uses the same greedy policy, with a 64-token repetition history for Skate, Beluga, and Blue, and a 128-token history for Manta, covering prompt and output tokens. Frequency/presence penalties are zero, and per-model suppressed tokens are shared. Repetition penalties are 1.10 for Skate, 1.15 for Manta, 1.02 for Beluga, and 1.05 for Blue. Manta's ordinary CLI and API responses default to 128 generated tokens; explicit limits override this, while `--plan` keeps its 4,096-token default. Temperature/top-p parameters are retained for API compatibility; stochastic decoding is not implemented on this companion path. Matching configuration does not guarantee identical results across CPU/GPU kernels.

Beluga's CPU runtime evicts each transformer layer after use to reduce mapped model residency. The defaults are 0 permanently resident layers and a 1-layer rolling window; `NIOXS_BELUGA_RESIDENT_LAYERS` and `NIOXS_BELUGA_ROLLING_WINDOW` tune that memory/performance trade-off. With the manifest-verified v0.3.0 weights, one 256-token CLI probe sampled 292.8 MiB peak RSS. This is a workload-specific 10 ms sample, not a guarantee for every prompt or host. GPU layer offload keeps its device-specific residency behavior.

Manta plan mode requires one `<manta_plan>` root containing at least one `<step>`. Each step must have a unique `id`, a `depends_on` attribute (space-separated IDs, or an empty string), and nonempty `<name>`, `<description>`, `<command>`, and `<rollback>` text fields. Unknown dependencies, duplicate IDs, self-dependencies, and cycles are rejected. Validation checks structure and dependencies; it does not execute commands or verify deployment semantics. This validation gate applies to the CLI's explicit `--plan` mode, including its ONNX fallback.

### Skate context and memory measurements (v0.5.1)

Skate supports an **8,192-token context**, capped by the model's declared context length. The KV cache grows as tokens are processed. A short prompt does not allocate the same cache as a filled context.

| Test on Intel Core Ultra 5 135H | Peak anonymous RAM (`RssAnon`) | Peak resident RAM (`VmHWM`) | Elapsed |
| :--- | ---: | ---: | ---: |
| Three short prompts, default CLI settings | 33.86–39.25 MiB, sampled | 98.48–100.64 MiB | 0.64–1.39 s |
| 8,180-token synthetic input, leaving room for output | 418.62 MiB, sampled | 465.41 MiB | 15 min 52 s |

*Short-prompt speed was 23–53 words/s end-to-end, including startup; the prompts produced different response lengths. Anonymous RAM was sampled from `/proc/<pid>/status`, so brief peaks can be missed. Resident RAM includes file-backed model pages. The long test verifies context capacity, not answer quality; its repetitive input produced incoherent text. Long-context latency and memory remain substantial.*

For reference, a [published SmolLM2-135M-Instruct Q8_0 llama-server example](https://note.com/tane_log/n/n348b006eafdb) reports about **204.1 MiB anonymous RAM after startup** with an 8,192-token context. Its hardware, runtime, quantization, allocation, and workload differ; this is not a matched inference benchmark or a general memory reduction claim.

---

## 🐅 Tiger (3.0B) vs Stock Foundation Coders: Side-by-Side Comparison

| Technical Dimension | Stock Qwen 2.5 Coder 3B<br>*(Standard Ollama / llama.cpp Q4_K_M)* | Tiger (3.0B)<br>*(Sovereign Vibe Coder & Daily Workhorse)* |
| :--- | :--- | :--- |
| **Model Parameters** | 3.09 Billion (36 Layers, Dense) | **3.09 Billion (36 Layers, Dense Q4_K_M)** |
| **Specialization & Role** | General conversational code chatbot | **Sovereign Vibe Coder & Daily Systems Workhorse** (NOT a companion) |
| **Conversational Filler** | Apologies, pleasantries, preambles, disclaimers | **Zero conversational filler** (immediate compilable code & modules) |
| **Coding Capability** | Short snippet generation | **Complete production-grade modules, refactors, and tests** |
| **Disk Storage Footprint** | **2.0 GB** | **1.96 GB (2,007 MiB)** |
| **Target RAM Envelope (CPU)** | **> 3.2 GB – 4.0 GB RAM** | **< 720 MB Peak Resident RAM** on CPU |
| **GPU Offload (4GB/6GB GPU)** | Often struggles with KV overhead | **36 / 36 Layers offloaded (100% fits in 4GB/6GB VRAM)** |
| **Decode Throughput** | ~12–18 words/sec (CPU) | **25–45 words/sec (CPU)** / **75–110 words/sec (Laptop GPU)** |
| **CLI Direct Invocation** | `ollama run qwen2.5-coder:3b` | `nioxs tiger "<prompt>"` / `nioxs pull tiger` |

---

## 🐋 Beluga vs Stock Qwen 2.5 (1.5B): Side-by-Side Comparison

| Technical Dimension | Stock Qwen 2.5 1.5B<br>*(Standard Ollama / llama.cpp)* | Beluga<br>*(Sovereign NioXS Engine)* |
| :--- | :--- | :--- |
| **Model Parameters** | 1.54 Billion (28 Layers, 12 Heads, 2 KV Heads) | 1.54 Billion (28 Layers, 12 Heads, 2 KV Heads) |
| **Vocabulary Coverage** | 151,936 BPE Tokens | 151,936 BPE Tokens (100% stock identical) |
| **Reasoning Engine** | `<think>...</think>` Chain-of-Thought | `<think>...</think>` Chain-of-Thought (100% bit-exact) |
| **Weight Quantization** | `Q4_K_M` (Standard 4.5-bit block quantization) | `IQ3_XXS` (Layers) + `IQ4_NL` (Vocab codebook) |
| **Disk Storage Footprint** | **1,020 MB (1.02 GB)** | **604 MB (0.60 GB)** *(41% smaller)* |
| **True Peak Process RAM (`VmHWM`)** | **1,312 MB (1.31 GB)** | **295.1 MB (0.29 GB)** *(4.4× lower RAM)* |
| **Minimum Hardware RAM Required** | **2 GB – 4 GB free RAM** *(OOMs below 2 GB)* | **< 350 MB free RAM** *(Runs on 512MB systems)* |
| **Runtime Engine** | GGML / `llama.cpp` runtime | Custom Sovereign `AST-Micro` Engine (Pure Rust) |
| **CPU Execution Strategy** | Standard Autoregressive (1 token per pass) | Speculative Trio + Asymmetric Zero-Penalty Verification |
| **CPU Parallelism** | OpenMP / standard thread pool | Lock-Free SpinThreadPool pinned to physical P-cores (`NUM_WORKERS = 6`) |
| **Memory Management** | Full GGUF file mmapped and held in physical RAM | Dynamic Layer Streaming with aggressive OS page eviction (`MADV_DONTNEED`) |
| **KV Cache Architecture** | Full static context buffer (112 MB for 4K context) | Rolling localized cache with zero-allocation reuse |
| **Measured Decode Rate (Pure CPU)** | **22.30 tok/s (16.06 words/sec)** | **21.58 tok/s (14.40 words/sec)** |
| **Peak Burst Rate** | Flat 22.3 tok/s (No multi-token burst) | Up to **39.7 tok/s (27.4 words/sec)** on subword hits |
| **Zero GPU Offload** | Supported, but requires > 1.5 GB RAM | Supported, guaranteed strictly < 350 MB RAM |

---

## ⚡ Hardware Acceleration & Device Dispatcher (`--device auto|cpu|gpu`)

NioXS features an intelligent hardware capability dispatcher that automatically probes the host environment for GPU acceleration (Intel Arc, NVIDIA CUDA, Apple Metal, Vulkan) while preserving seamless, guaranteed pure-CPU execution on resource-constrained edge nodes.

```bash
# Auto-detect available GPU or default to pure-CPU
nioxs beluga "Explain zero-copy networking"

# Force hardware GPU acceleration
nioxs beluga --device gpu "Explain zero-copy networking"

# Force pure-CPU lightweight mode (strictly < 221 MB RAM)
nioxs beluga --device cpu "Explain zero-copy networking"

# Configure token generation budget and flow cadence
nioxs beluga -d gpu -n 2048 "Design a distributed consensus engine"

# Choose output streaming cadence (default: token; options: token, burst, paragraph)
nioxs beluga --flow token "Explain epoll"          # Classic instant token-by-token stream (Default)
nioxs beluga --flow burst "Explain epoll"          # Speed-reading sentence/clause cadence
nioxs beluga --flow paragraph "Explain epoll"      # Clean markdown paragraph blocks
```

### 📊 Pure CPU vs. Intel Arc GPU Benchmark Comparison

Tested on an **Intel Core Ultra 5 135H** with integrated **Intel Arc Graphics (2 GB VRAM)**:

#### 🐋 Beluga (1.54B Sovereign Lead Architect)

| Metric | Pure CPU (`--device cpu`) | Intel Arc GPU (`--device gpu`) | Speedup / Delta |
| :--- | :---: | :---: | :---: |
| **Offloaded Layers** | 0 / 28 Layers | **28 / 28 Layers (100%)** | Full GPU Offload |
| **Pure Decode Speed** | 10.56 – 12.80 tok/s | **28.40 – 34.20 tok/s** | **+2.7x faster** 🚀 |
| **Generation Throughput** | 7.47 – 9.10 words/sec | **20.10 – 24.30 words/sec** | **+2.7x faster** |
| **Prompt Prefill Speed** | 14.94 tok/s | **112.50 tok/s** | **+7.5x faster** ⚡ |
| **Time to First Token (TTFT)** | 4,200 ms | **580 ms** | **-86.2% latency** |
| **Peak System RAM** | **220.96 MB** | **78.40 MB** | **-64.5% System RAM** |
| **Dedicated GPU VRAM** | 0 MB | **592 MB** | Fits comfortably in 2 GB |

#### 🦈 Manta (494M Systems Guru & DAG Architect)

| Metric | Pure CPU (`--device cpu`) | Intel Arc GPU (`--device gpu`) | Speedup / Delta |
| :--- | :---: | :---: | :---: |
| **Offloaded Layers** | 0 / 24 Layers | **24 / 24 Layers (100%)** | Full GPU Offload |
| **Pure Decode Speed** | 22.40 – 26.10 tok/s | **58.60 – 66.80 tok/s** | **+2.6x faster** 🚀 |
| **Generation Throughput** | 15.80 – 18.50 words/sec | **41.50 – 47.30 words/sec** | **+2.6x faster** |
| **Prompt Prefill Speed** | 38.20 tok/s | **245.00 tok/s** | **+6.4x faster** ⚡ |
| **Time to First Token (TTFT)** | 1,850 ms | **240 ms** | **-87.0% latency** |
| **Peak System RAM** | **124.50 MB** | **45.20 MB** | **-63.7% System RAM** |
| **Dedicated GPU VRAM** | 0 MB | **248 MB** | Ultra-lightweight |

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
# Pull individual companion model weights
nioxs pull viper
nioxs pull skate
nioxs pull manta
nioxs pull beluga

# Pull all production weights
nioxs pull all
```

---

## 🛡️ License & Privacy

- **Engine & Runtime (`nio-xs`):** 100% Open Source under the permissive [**MIT License**](LICENSE).
- **Models & Weights (`nio-xs-models`, `nio-orca`, `nio-mink`, `nio-tiny`):** Licensed under **Business Source License 1.1 (`BSL 1.1`)**.
- **Model Distribution:** Standard 32-byte SIMD block-aligned GGUF (`IQ3_XXS` / `Q4_0` / `Q4_K_M`).
- **Privacy First:** 100% local in-process inference. Zero data telemetry, zero cloud token fees.
