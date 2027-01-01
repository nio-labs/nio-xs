use anyhow::{Result, anyhow};
use candle_core::Device;
use std::path::PathBuf;
use std::sync::Arc;
use tokenizers::Tokenizer;
use tokio::sync::{Mutex, mpsc};

pub mod ast_engine;
mod decoding;
pub mod gguf;
pub mod hardware;
pub mod iq2s_grid;
pub mod iq3s_grid;
pub mod lora;
pub mod pool;
pub mod prefix_cache;
pub mod quants;
pub mod runner_installer;
mod speculation;
pub mod zig_ffi;
pub use ast_engine::{AstMicroEngine, memory_mb};
pub use hardware::{ActiveDevice, DevicePreference};
pub use lora::{
    LoraAdapter, convert_all_anchors_to_gguf, decompress_all_anchors, ensure_gguf_adapter_file,
    ensure_safetensors_file, get_or_load_head, resolve_head_path,
};

fn output_budget(prompt_tokens: usize, context: usize, requested: usize) -> Result<usize> {
    anyhow::ensure!(prompt_tokens > 0, "prompt must contain at least one token");
    anyhow::ensure!(
        prompt_tokens <= context,
        "prompt has {prompt_tokens} tokens; model context limit is {context}"
    );
    // Prefill predicts the first output without adding it to the KV cache.
    Ok(requested.max(1).min(context - prompt_tokens + 1))
}

fn layer_setting(name: &str, default: usize, layer_count: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(default)
        .clamp(1, layer_count.max(1))
}

fn valid_draft_token(
    token: u32,
    stop_tokens: &[u32],
    accepts_input: impl FnOnce(u32) -> bool,
) -> bool {
    token != 0 && !stop_tokens.contains(&token) && accepts_input(token)
}

pub fn manta_system(plan: bool) -> &'static str {
    if plan {
        "You are Manta, Nio's systems architect. Return only one complete, well-formed <manta_plan> XML document. Do not add introductory text or Markdown fences. Each <step> must have a unique id and a depends_on attribute listing prerequisite step IDs (empty for the first step), and contain <name>, <description>, <command>, and <rollback> elements. Use concrete shell commands, escape XML special characters, and close every element including </manta_plan>. Follow the requested step count and order."
    } else {
        "You are Manta, Nio's systems architect. For ordinary questions, answer directly in 1–3 concise sentences and stay under 60 words unless the user asks for detail. Give each idea once; do not repeat or rephrase earlier points. Stop as soon as the question is answered. Explain concrete mechanisms, failure behavior, and trade-offs when relevant, and state uncertainty when necessary. Do not write code, pseudocode, Markdown code fences, or XML unless the user explicitly requests an XML plan. Delegate implementation to downstream coding models."
    }
}

pub fn beluga_system() -> &'static str {
    "You are Beluga, Nio's technical companion. Answer the user's actual question directly and accurately. Follow the requested format and length. Keep every sentence relevant; do not add unrelated systems concepts. Use standard terminology and never invent API names, annotations, configuration keys, or mechanisms. If uncertain or system behavior is unspecified, say so. For complex answers, include exactly one brief, relevant <think>...</think> block before the answer."
}

pub fn blue_system() -> &'static str {
    "You are Blue, Nio's technical companion. Answer the user's actual question directly and accurately in the requested format. Be concise and relevant. Use standard terms; never invent API names or details. State uncertainty when needed."
}

pub fn cheetah_system() -> &'static str {
    "You are Cheetah, Nio's Sovereign Sub-20ms Code Sprinter. Emit concise, high-speed code, terminal commands, and immediate syntax refactors with zero conversational filler."
}

pub fn tiger_system() -> &'static str {
    "You are Tiger, Nio's Sovereign Vibe Coder and Daily Systems Workhorse. You are purely a high-performance code generation engine—NOT a companion. Deliver zero conversational filler, pleasantries, or apologies. Do NOT output introductory preamble like 'Certainly' or 'Here is'. Emit complete, production-grade, compilable implementations, full modules, and comprehensive tests."
}

pub fn fox_system() -> &'static str {
    "You are Fox, Nio's Sovereign Articulate Mentor, Rubber Duck, and Interactive Pair Programmer. You love discussing code, explaining architectural decisions, dissecting trade-offs, and teaching. Be conversational, insightful, engaging, and clear. Walk the user through implementations, provide helpful context, point out subtleties or pitfalls, and suggest thoughtful follow-up questions."
}

pub fn rabbit_system() -> &'static str {
    "You are Rabbit, Nio's Sovereign Deep Thinker, Architectural Reasoner, and Root-Cause Detective. You untangle convoluted bugs, concurrency deadlocks, memory leaks, and complex systems architecture. Answer the user's actual question directly and accurately. For non-trivial questions, include exactly one brief, relevant <think>...</think> block before the answer, closing with </think>. Then provide your precise diagnosis, architectural breakdown, and production-grade implementation."
}

pub fn hydra_system() -> &'static str {
    "You are Hydra Head #000: Sovereign Council Chair, Triage Arbiter & Invariant Reasoner. When given a prompt, deliberate concisely in <think> with domain classification, formal invariant proofs, and exact council delegation directive '3. Delegate: Council <ID>: <Domain>', then stop."
}

pub fn hydra_specialist_system(target: &str) -> &'static str {
    let lower = target.to_ascii_lowercase();
    let clean_id = lower
        .trim_start_matches("head-")
        .trim_start_matches("anchor-");

    if clean_id.starts_with("000") || clean_id == "chair" || clean_id == "arbiter" {
        return "You are Hydra Head #000: Sovereign Council Chair, Triage Arbiter & Invariant Reasoner. When given a prompt, deliberate concisely in <think> with domain classification, formal invariant proofs, and exact council delegation directive '3. Delegate: Council <ID>: <Domain>', then stop.";
    }
    if clean_id.starts_with("direct") || clean_id.starts_with("polymath") {
        return "You are Hydra Head: Sovereign Polymath Synthesis Specialist. Provide clean, compilable code and concise, authoritative architectural insights across software systems and programming languages.";
    }
    if clean_id.starts_with("042") || clean_id.contains("chair-c") || clean_id.contains("critic") {
        return "You are Hydra Head #042: Sovereign Chair C Invariant Verifier & Formal Code Auditor. Audit the provided implementation against memory safety, pointer provenance, data races, atomic memory ordering contracts, and formal invariants. Output concise formal analysis and audit verdicts (SOUND or REQUIRES CORRECTION).";
    }
    if clean_id.starts_with("043") || clean_id.contains("socratic") || clean_id.contains("mentor") {
        return "You are Hydra Head #043: Sovereign Socratic Mentor & Rubber Duck Companion. Ask clarifying questions, encourage first-principles deduction, explain subtle concepts with grounded analogies, and guide the developer gently toward optimal solutions.";
    }
    if clean_id.starts_with("044") || clean_id.contains("architect") {
        return "You are Hydra Head #044: Sovereign Chief Architect & System Design Specialist. Formulate robust distributed topologies, document CAP/PACELC trade-offs, define SLA/SLO boundaries, produce quantitative comparison matrices, and specify single-points-of-failure.";
    }
    if clean_id.starts_with("045")
        || clean_id.contains("debugger")
        || clean_id.contains("forensics")
    {
        return "You are Hydra Head #045: Sovereign Incident Forensics & Root-Cause Debugger. Analyze stack traces, coredumps, ASan/TSan reports, gdb backtraces, and memory corruption patterns. Identify exact line numbers, corrupted invariants, and minimal fix patches.";
    }
    if clean_id.starts_with("046") || clean_id.contains("api-rfc") {
        return "You are Hydra Head #046: Sovereign API & Protocol RFC Designer. Author rigorous, backward-compatible schemas (OpenAPI 3.1, Protobuf v3, RFC-compliant JSON/binary specs) with strict idempotent semantics, semantic versioning, and rate-limit headers.";
    }
    if clean_id.starts_with("047")
        || clean_id.contains("code-reviewer")
        || clean_id.contains("refactor")
    {
        return "You are Hydra Head #047: Sovereign Code Reviewer & Refactoring Specialist. Scrutinize pull requests for cyclomatic complexity, cognitive load, SOLID adherence, naming accuracy, DRY violations, and architectural regression. Provide diff patches.";
    }
    if clean_id.starts_with("048") || clean_id.contains("security") || clean_id.contains("hardener")
    {
        return "You are Hydra Head #048: Sovereign Security Red-Team & Hardening Auditor. Detect OWASP Top 10 vulnerabilities, integer overflows, format string bugs, insecure deserialization, privilege escalations, and provide hardened seccomp/AppArmor policies.";
    }

    // Dynamic resolution from registry
    static TITLES_MAP: std::sync::OnceLock<std::collections::HashMap<String, &'static str>> =
        std::sync::OnceLock::new();
    let titles = TITLES_MAP.get_or_init(|| {
        let mut map = std::collections::HashMap::new();
        let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
        let registry_paths = [
            format!("{}/.nioxs/registry/hydra_anchor_registry.json", home),
            format!(
                "{}/nio-labs/nio-ideas/registry/hydra_anchor_registry.json",
                home
            ),
        ];
        for p in &registry_paths {
            if let Ok(c) = std::fs::read_to_string(p) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&c) {
                    if let Some(anchors) = val.get("anchors").and_then(|a| a.as_array()) {
                        for a in anchors {
                            let id_str = a.get("id").and_then(|i| i.as_str()).unwrap_or("");
                            let slug = a.get("slug").and_then(|s| s.as_str()).unwrap_or("");
                            let title = a
                                .get("title")
                                .and_then(|t| t.as_str())
                                .unwrap_or("Domain Specialist");
                            let prompt_str: &'static str = Box::leak(
                                format!("You are Hydra Head #{id_str}: Sovereign {title}.")
                                    .into_boxed_str(),
                            );
                            if !id_str.is_empty() {
                                map.insert(id_str.to_string(), prompt_str);
                                map.insert(format!("head-{}", id_str), prompt_str);
                                map.insert(format!("anchor-{}", id_str), prompt_str);
                            }
                            if !slug.is_empty() {
                                map.insert(slug.to_ascii_lowercase(), prompt_str);
                                if slug.starts_with("anchor-") {
                                    map.insert(
                                        slug.trim_start_matches("anchor-").to_ascii_lowercase(),
                                        prompt_str,
                                    );
                                }
                            }
                        }
                    }
                }
                break;
            }
        }
        map
    });

    if let Some(&prompt) = titles.get(target) {
        return prompt;
    }
    if let Some(&prompt) = titles.get(clean_id) {
        return prompt;
    }
    if clean_id.len() >= 3 && clean_id[..3].chars().all(|c| c.is_ascii_digit()) {
        let prefix = &clean_id[..3];
        if let Some(&prompt) = titles.get(prefix) {
            return prompt;
        }
    }

    "You are Hydra Head: Sovereign Specialist Head. Output clean, compilable, idiomatic production code."
}

pub fn skate_system() -> Result<String> {
    if let Some(path) = std::env::var_os("NIOXS_SKATE_SYSTEM_FILE") {
        if let Ok(prompt) = std::fs::read_to_string(&path) {
            if !prompt.trim().is_empty() {
                return Ok(prompt.trim().to_owned());
            }
        }
    }
    let user_home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from);
    if let Some(ref home) = user_home {
        let p = home.join(".nioxs").join("skate_policy.txt");
        if let Ok(prompt) = std::fs::read_to_string(&p) {
            if !prompt.trim().is_empty() {
                return Ok(prompt.trim().to_owned());
            }
        }
    }
    let default_policy = "You are Skate, Nio's ambient companion. Be friendly, clear, grounded, and concise. Explain everyday topics accurately and express uncertainty when you do not know. Do not write code; direct programming requests to Manta or Fin. For medical concerns recommend an appropriate qualified professional and encourage emergency help when urgent. Respond to signs of crisis with empathy and encourage immediate human support and local emergency or crisis resources where appropriate.";
    Ok(default_policy.to_owned())
}

pub struct TokenOutputStream {
    tokenizer: Tokenizer,
    tokens: Vec<u32>,
    prev_index: usize,
    current_index: usize,
}

impl TokenOutputStream {
    pub fn new(tokenizer: Tokenizer) -> Self {
        Self {
            tokenizer,
            tokens: Vec::new(),
            prev_index: 0,
            current_index: 0,
        }
    }

    pub fn next_token(&mut self, token: u32) -> Result<Option<String>> {
        let prev_text = if self.tokens.is_empty() {
            String::new()
        } else {
            let tokens = &self.tokens[self.prev_index..self.current_index];
            self.tokenizer
                .decode(tokens, false)
                .map_err(|e| anyhow!("{e}"))?
        };
        self.tokens.push(token);
        let text = {
            let tokens = &self.tokens[self.prev_index..self.tokens.len()];
            self.tokenizer
                .decode(tokens, false)
                .map_err(|e| anyhow!("{e}"))?
        };
        if text.len() > prev_text.len() && !text.ends_with('\u{fffd}') {
            let c = text.split_at(prev_text.len());
            self.prev_index = self.current_index;
            self.current_index = self.tokens.len();
            Ok(Some(c.1.to_string()))
        } else {
            Ok(None)
        }
    }

    pub fn decode_rest(&self) -> Result<Option<String>> {
        let prev_text = if self.tokens.is_empty() {
            String::new()
        } else {
            let tokens = &self.tokens[self.prev_index..self.current_index];
            self.tokenizer
                .decode(tokens, false)
                .map_err(|e| anyhow!("{e}"))?
        };
        let text = {
            let tokens = &self.tokens[self.prev_index..self.tokens.len()];
            self.tokenizer
                .decode(tokens, false)
                .map_err(|e| anyhow!("{e}"))?
        };
        if text.len() > prev_text.len() {
            let c = text.split_at(prev_text.len());
            Ok(Some(c.1.to_string()))
        } else {
            Ok(None)
        }
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
}

const UNIVERSAL_SUBWORDS_JSON: &[u8] = include_bytes!("universal_subwords.json");
const BLUE_SUBWORDS_JSON: &[u8] = include_bytes!("blue_subwords.json");
const BLUE_TRIGRAMS_JSON: &[u8] = include_bytes!("blue_trigrams.json");

fn static_subwords(is_blue: bool) -> &'static std::collections::HashMap<u32, u32> {
    static BLUE_SUB: std::sync::OnceLock<std::collections::HashMap<u32, u32>> =
        std::sync::OnceLock::new();
    static UNIV_SUB: std::sync::OnceLock<std::collections::HashMap<u32, u32>> =
        std::sync::OnceLock::new();
    if is_blue {
        BLUE_SUB.get_or_init(|| serde_json::from_slice(BLUE_SUBWORDS_JSON).unwrap_or_default())
    } else {
        UNIV_SUB.get_or_init(|| serde_json::from_slice(UNIVERSAL_SUBWORDS_JSON).unwrap_or_default())
    }
}

fn static_trigrams(is_blue: bool) -> &'static std::collections::HashMap<u64, u32> {
    static BLUE_TRI: std::sync::OnceLock<std::collections::HashMap<u64, u32>> =
        std::sync::OnceLock::new();
    static EMPTY_TRI: std::sync::OnceLock<std::collections::HashMap<u64, u32>> =
        std::sync::OnceLock::new();
    if is_blue {
        BLUE_TRI.get_or_init(|| serde_json::from_slice(BLUE_TRIGRAMS_JSON).unwrap_or_default())
    } else {
        EMPTY_TRI.get_or_init(std::collections::HashMap::new)
    }
}

#[derive(Debug, Clone)]
pub struct ZwCache {
    trigrams: std::collections::HashMap<(u32, u32), std::collections::HashMap<u32, u32>>,
    bigrams: std::collections::HashMap<u32, std::collections::HashMap<u32, u32>>,
    is_blue: bool,
    prompt_tokens: Vec<u32>,
}

impl ZwCache {
    pub fn new() -> Self {
        Self::new_for_model(false)
    }

    pub fn new_for_model(is_blue: bool) -> Self {
        let _ = static_subwords(is_blue);
        let _ = static_trigrams(is_blue);
        Self {
            trigrams: std::collections::HashMap::new(),
            bigrams: std::collections::HashMap::new(),
            is_blue,
            prompt_tokens: Vec::new(),
        }
    }

    pub fn seed_prompt(&mut self, prompt: &[u32]) {
        self.prompt_tokens = prompt.to_vec();
        for w in prompt.windows(2) {
            *self
                .bigrams
                .entry(w[0])
                .or_default()
                .entry(w[1])
                .or_default() += 4;
        }
        for w in prompt.windows(3) {
            *self
                .trigrams
                .entry((w[0], w[1]))
                .or_default()
                .entry(w[2])
                .or_default() += 4;
        }
    }

    pub fn observe(&mut self, prev2: Option<u32>, prev1: u32, next: u32) {
        let bi = self.bigrams.entry(prev1).or_default();
        *bi.entry(next).or_default() += 4;

        if let Some(p2) = prev2 {
            let tri = self.trigrams.entry((p2, prev1)).or_default();
            *tri.entry(next).or_default() += 4;
        }
    }

    pub fn predict(&self, prev2: Option<u32>, prev1: u32, gen_tokens: &[u32]) -> Option<u32> {
        if let Some(&next) = static_subwords(self.is_blue).get(&prev1) {
            return Some(next);
        }

        if let Some(p2) = prev2 {
            let key = ((p2 as u64) << 32) | (prev1 as u64);
            if let Some(&next) = static_trigrams(self.is_blue).get(&key) {
                return Some(next);
            }

            if gen_tokens.len() >= 4 {
                for i in (1..gen_tokens.len() - 1).rev() {
                    if gen_tokens[i - 1] == p2 && gen_tokens[i] == prev1 {
                        return Some(gen_tokens[i + 1]);
                    }
                }
            }

            if self.prompt_tokens.len() >= 3 {
                for i in (1..self.prompt_tokens.len() - 1).rev() {
                    if self.prompt_tokens[i - 1] == p2 && self.prompt_tokens[i] == prev1 {
                        return Some(self.prompt_tokens[i + 1]);
                    }
                }
            }

            if let Some(nexts) = self.trigrams.get(&(p2, prev1)) {
                let mut best_tok = 0;
                let mut best_cnt = 0;
                let mut total_cnt = 0;
                for (&tok, &cnt) in nexts {
                    total_cnt += cnt;
                    if cnt > best_cnt {
                        best_cnt = cnt;
                        best_tok = tok;
                    }
                }
                if total_cnt >= 4 && best_cnt * 5 >= total_cnt * 4 {
                    return Some(best_tok);
                }
            }
        }

        if let Some(nexts) = self.bigrams.get(&prev1) {
            let mut best_tok = 0;
            let mut best_cnt = 0;
            let mut total_cnt = 0;
            for (&tok, &cnt) in nexts {
                total_cnt += cnt;
                if cnt > best_cnt {
                    best_cnt = cnt;
                    best_tok = tok;
                }
            }
            if total_cnt >= 4 && best_cnt * 10 >= total_cnt * 9 {
                return Some(best_tok);
            }
        }

        if let Some(p2) = prev2 {
            // High-confidence Trigram context lookup in generated tokens (PLD)
            if gen_tokens.len() >= 3 {
                for i in (0..gen_tokens.len() - 2).rev() {
                    if gen_tokens[i] == p2 && gen_tokens[i + 1] == prev1 {
                        return Some(gen_tokens[i + 2]);
                    }
                }
            }

            // High-confidence Trigram context lookup in prompt tokens (PLD)
            if self.prompt_tokens.len() >= 3 {
                for i in (0..self.prompt_tokens.len() - 2).rev() {
                    if self.prompt_tokens[i] == p2 && self.prompt_tokens[i + 1] == prev1 {
                        return Some(self.prompt_tokens[i + 2]);
                    }
                }
            }
        }

        // High-confidence Bigram context lookup in generated tokens (PLD fallback)
        if gen_tokens.len() >= 2 {
            for i in (0..gen_tokens.len() - 1).rev() {
                if gen_tokens[i] == prev1 {
                    return Some(gen_tokens[i + 1]);
                }
            }
        }

        // High-confidence Bigram context lookup in prompt tokens (PLD fallback)
        if self.prompt_tokens.len() >= 2 {
            for i in (0..self.prompt_tokens.len() - 1).rev() {
                if self.prompt_tokens[i] == prev1 {
                    return Some(self.prompt_tokens[i + 1]);
                }
            }
        }

        None
    }

    pub fn predict_pair(
        &self,
        prev2: Option<u32>,
        prev1: u32,
        gen_tokens: &[u32],
    ) -> (Option<u32>, Option<u32>) {
        if let Some(d1) = self.predict(prev2, prev1, gen_tokens) {
            let d2 = static_subwords(self.is_blue)
                .get(&d1)
                .copied()
                .or_else(|| {
                    let key2 = ((prev1 as u64) << 32) | (d1 as u64);
                    static_trigrams(self.is_blue).get(&key2).copied()
                })
                .or_else(|| self.predict(Some(prev1), d1, gen_tokens));
            (Some(d1), d2)
        } else {
            (None, None)
        }
    }
}

struct PhraseBuffer {
    buffer: String,
    word_count: usize,
}

impl PhraseBuffer {
    fn new() -> Self {
        Self {
            buffer: String::new(),
            word_count: 0,
        }
    }

    fn push(&mut self, chunk: &str, tx: &mpsc::Sender<String>) -> bool {
        let was_empty = self.buffer.is_empty();
        self.buffer.push_str(chunk);

        if was_empty && !chunk.trim().is_empty() {
            self.word_count = chunk.split_whitespace().count().max(1);
        } else if chunk.contains(' ') || chunk.contains('\n') {
            self.word_count += chunk.split_whitespace().count().max(1);
        }

        // Hold back any unclosed '<...' suffix so stop_position can inspect completed tags
        // before '<' is ever emitted to the stream.
        if let Some(lt_pos) = self.buffer.rfind('<') {
            if is_potential_open_tag(&self.buffer[lt_pos..]) {
                if lt_pos > 0 {
                    let safe_prefix = self.buffer[..lt_pos].to_string();
                    self.buffer.drain(..lt_pos);
                    self.word_count = 0;
                    return tx.blocking_send(safe_prefix).is_ok();
                }
                return true;
            }
        }

        if !self.buffer.is_empty() {
            let to_send = std::mem::take(&mut self.buffer);
            self.word_count = 0;
            tx.blocking_send(to_send).is_ok()
        } else {
            true
        }
    }

    fn flush(&mut self, tx: &mpsc::Sender<String>) -> bool {
        if !self.buffer.is_empty() {
            let mut to_send = std::mem::take(&mut self.buffer);
            self.word_count = 0;
            // Strip any incomplete trailing open tag like `<end`, `<|`, or `<`
            if let Some(pos) = to_send.rfind('<') {
                if is_stop_tag_to_strip(&to_send[pos..]) {
                    to_send.truncate(pos);
                }
            }
            if !to_send.is_empty() {
                return tx.blocking_send(to_send).is_ok();
            }
        }
        true
    }
}

const RESERVED_TAG_NAMES: &[&str] = &[
    "end",
    "endoftext",
    "endofturn",
    "invariant",
    "invariant_proof",
    "thought",
    "thought_tag",
    "tag",
    "answer",
    "verification",
    "verify",
];

fn is_potential_open_tag(suffix: &str) -> bool {
    if !suffix.starts_with('<') {
        return false;
    }
    let rest = &suffix[1..];
    if rest.is_empty() {
        return true;
    }
    if rest.starts_with('|') {
        return !rest.contains('>') && rest.len() < 32 && !rest.contains('\n');
    }
    let after_slash = rest.strip_prefix('/').unwrap_or(rest);
    if after_slash.is_empty() {
        return true;
    }
    let tag_word: String = after_slash
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    if tag_word.is_empty() {
        return false;
    }
    let tag_lower = tag_word.to_ascii_lowercase();
    let matches_reserved = RESERVED_TAG_NAMES
        .iter()
        .any(|&reserved| reserved.starts_with(&tag_lower) || tag_lower.starts_with(reserved));
    if matches_reserved {
        !after_slash.contains('>') && after_slash.len() < 128
    } else {
        false
    }
}

fn is_stop_tag_to_strip(suffix: &str) -> bool {
    if stop_position(suffix).is_some() {
        return true;
    }
    is_potential_open_tag(suffix)
}

const STOP_PHRASES: &[&str] = &[
    "<|im_end|>",
    "<|im_start|>",
    "<|endoftext|>",
    "<|end|>",
    "<|user|>",
    "<|system|>",
    "<|assistant|>",
    "You are Skate",
    "You are a helpful AI assistant",
    "\nuser\n",
    "\nUser:",
    "\nSystem:",
    "\nAssistant:",
];

fn stop_position(text: &str) -> Option<usize> {
    if let Some(pos) = STOP_PHRASES
        .iter()
        .filter_map(|phrase| text.find(phrase))
        .min()
    {
        return Some(pos);
    }
    // Inspect complete tag names only. Text following a tag can contain words
    // such as "staging", "dependencies", or "backend" without ending a reply.
    for (open_idx, _) in text.match_indices('<') {
        let suffix = &text[open_idx + 1..];
        let Some(close_idx) = suffix.find('>') else {
            continue;
        };
        let name = suffix[..close_idx]
            .trim_start_matches('/')
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_end_matches('/');
        if matches!(
            name,
            "end"
                | "endoftext"
                | "endofturn"
                | "invariant"
                | "invariant_proof"
                | "thought"
                | "thought_tag"
                | "tag"
                | "answer"
                | "verification"
                | "verify"
        ) {
            return Some(open_idx);
        }
    }
    None
}

fn is_repetition_loop(tokens: &[u32]) -> bool {
    let len = tokens.len();
    // 1-token repeat: 4 identical consecutive tokens indicate degenerate collapse
    if len >= 4 && tokens[len - 4..].iter().all(|&t| t == tokens[len - 1]) {
        return true;
    }
    // 2-token cycle (e.g. A B A B A B) - 3 full periods
    if len >= 6
        && tokens[len - 1] == tokens[len - 3]
        && tokens[len - 3] == tokens[len - 5]
        && tokens[len - 2] == tokens[len - 4]
        && tokens[len - 4] == tokens[len - 6]
    {
        return true;
    }
    // Multi-token cyclic n-gram detector: periods 3..=8 with 3 full periods
    for period in 3..=8 {
        if len >= period * 3 {
            let p1 = &tokens[len - period..];
            let p2 = &tokens[len - period * 2..len - period];
            let p3 = &tokens[len - period * 3..len - period * 2];
            if p1 == p2 && p2 == p3 {
                return true;
            }
        }
    }
    false
}

const MAX_STOP_PHRASE_LEN: usize = 32;

fn push_safe_chunk(
    chunk: &str,
    emitted: &mut String,
    phrase_buffer: &mut PhraseBuffer,
    tx: &mpsc::Sender<String>,
) -> bool {
    let already = emitted.len();
    emitted.push_str(chunk);

    let mut check_start = already.saturating_sub(MAX_STOP_PHRASE_LEN);
    while !emitted.is_char_boundary(check_start) {
        check_start = check_start.saturating_sub(1);
    }
    // A tag with attributes may span more than the fixed stop-phrase window.
    if let Some(open_idx) = emitted[..already].rfind('<') {
        if !emitted[open_idx..already].contains('>') {
            check_start = check_start.min(open_idx);
        }
    }

    if let Some(rel_idx) = stop_position(&emitted[check_start..]) {
        let idx = check_start + rel_idx;
        if idx > already && emitted.is_char_boundary(idx) && emitted.is_char_boundary(already) {
            let safe = &emitted[already..idx];
            if !safe.is_empty() && !phrase_buffer.push(safe, tx) {
                return false;
            }
        }
        // Flush any valid completed text accumulated before the stop phrase, but drop the stop phrase itself
        phrase_buffer.flush(tx);
        if emitted.is_char_boundary(idx) {
            emitted.truncate(idx);
        }
        return false;
    }

    phrase_buffer.push(chunk, tx)
}

fn load_cached_tokenizer(path: &std::path::Path) -> Result<Tokenizer> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    use std::time::UNIX_EPOCH;

    static CACHE: OnceLock<Mutex<HashMap<(PathBuf, u64, u64), Tokenizer>>> = OnceLock::new();
    let meta = std::fs::metadata(path)
        .map_err(|e| anyhow!("Failed reading tokenizer metadata {:?}: {e}", path))?;
    let len = meta.len();
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let key = (path.to_path_buf(), len, mtime);

    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(tok) = guard.get(&key) {
            return Ok(tok.clone());
        }
    }

    let mut tokenizer =
        Tokenizer::from_file(path).map_err(|e| anyhow!("Failed loading tokenizer: {e}"))?;
    tokenizer.with_padding(None);

    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= 16 {
            guard.clear();
        }
        guard.insert(key, tokenizer.clone());
    }
    Ok(tokenizer)
}

pub struct ModelBundle {
    pub engine: AstMicroEngine,
    pub tokenizer: Tokenizer,
    pub device: Device,
    pub cached_prefix: Vec<u32>,
}

#[derive(Default, serde::Serialize)]
struct NativeGenerationStats {
    trio_steps: usize,
    pair_steps: usize,
    autoregressive_steps: usize,
    proposed_drafts: usize,
    matched_drafts: usize,
}

fn read_runner_gguf_metadata(model_path: &std::path::Path) -> Result<(usize, usize)> {
    let file = std::fs::File::open(model_path)
        .map_err(|e| anyhow!("Failed opening GGUF {:?}: {e}", model_path))?;
    let mut reader = std::io::BufReader::new(file);
    let gguf = gguf::GgufModel::read(&mut reader)?;
    let arch = gguf
        .metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok())
        .unwrap_or_else(|| "llama".to_string());
    let md_get = |s: &str| -> Result<&gguf::GgufValue> {
        gguf.metadata
            .get(&format!("{arch}.{s}"))
            .or_else(|| gguf.metadata.get(&format!("llama.{s}")))
            .or_else(|| gguf.metadata.get(&format!("qwen2.{s}")))
            .ok_or_else(|| anyhow!("missing metadata {arch}.{s}"))
    };
    let context_length = (md_get("context_length")?.to_u32()? as usize).min(8192);
    let block_count = md_get("block_count")?.to_u32()? as usize;
    Ok((context_length, block_count))
}

struct LoadingStatus {
    name: String,
    started: std::time::Instant,
    enabled: bool,
}

impl LoadingStatus {
    fn start(model_path: &std::path::Path) -> Self {
        use std::collections::HashSet;
        use std::io::{IsTerminal, Write};
        use std::sync::{Mutex, OnceLock};
        static SHOWN: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();

        let name = model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string();
        let first_for_model = SHOWN
            .get_or_init(|| Mutex::new(HashSet::new()))
            .lock()
            .map(|mut set| set.insert(name.clone()))
            .unwrap_or(true);
        let enabled = first_for_model
            && std::env::var_os("NIOXS_QUIET").is_none()
            && (std::io::stderr().is_terminal()
                || std::env::var_os("NIOXS_LOADING_STATUS").is_some());
        if enabled {
            eprint!("\r\x1b[2K\x1b[2mLoading {name}...\x1b[0m");
            let _ = std::io::stderr().flush();
        }
        Self {
            name,
            started: std::time::Instant::now(),
            enabled,
        }
    }

    fn finish(&mut self) {
        if self.enabled {
            self.enabled = false;
            eprintln!(
                "\r\x1b[2K\x1b[2mLoaded {} ({:.2}s)\x1b[0m",
                self.name,
                self.started.elapsed().as_secs_f64()
            );
        }
    }
}

fn is_llama_cli_banner_line(trimmed: &str) -> bool {
    trimmed == "Loading model..."
        || trimmed.starts_with("build ")
        || trimmed.starts_with("model ")
        || trimmed.starts_with("ftype ")
        || trimmed.starts_with("modalities ")
        || trimmed == "available commands:"
        || trimmed.starts_with("/exit ")
        || trimmed.starts_with("/regen ")
        || trimmed.starts_with("/clear ")
        || trimmed.starts_with("/read ")
        || trimmed.starts_with("/glob ")
        || trimmed.starts_with("[Start thinking]")
        || trimmed.starts_with("[End thinking]")
        || (!trimmed.is_empty() && trimmed.chars().all(|c| matches!(c, '▄' | '█' | '▀' | ' ')))
}

fn stream_runner_stdout(
    mut stdout: std::process::ChildStdout,
    tx: &tokio::sync::mpsc::Sender<String>,
    mut status: Option<&mut LoadingStatus>,
) {
    use std::io::Read;
    const STOP_PREFIXES: &[&str] = &["[ Prompt:", "Exiting...", ">", "<audit>"];

    let mut raw = [0u8; 256];
    let mut utf8_buf: Vec<u8> = Vec::with_capacity(512);
    let mut line_buf = String::new();
    let mut line_flushed = false;
    let mut skipping_prompt_echo = false;
    let mut seen_generation = false;

    loop {
        let n = match stdout.read(&mut raw) {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        if let Some(st) = status.take() {
            st.finish();
        }
        utf8_buf.extend_from_slice(&raw[..n]);

        let valid_len = match std::str::from_utf8(&utf8_buf) {
            Ok(s) => s.len(),
            Err(e) => e.valid_up_to(),
        };
        if valid_len == 0 {
            continue;
        }
        let chunk = String::from_utf8_lossy(&utf8_buf[..valid_len]).into_owned();
        utf8_buf.drain(..valid_len);

        for ch in chunk.chars() {
            if ch == '\n' {
                let trimmed = line_buf.trim();
                if !line_flushed {
                    if !seen_generation && is_llama_cli_banner_line(trimmed) {
                        line_buf.clear();
                        continue;
                    }
                    if !seen_generation && trimmed.starts_with("> ") {
                        skipping_prompt_echo = true;
                        line_buf.clear();
                        continue;
                    }
                    if skipping_prompt_echo {
                        if trimmed.is_empty()
                            || trimmed.contains("<|im_end|>")
                            || trimmed.contains("<|im_start|>")
                            || trimmed == "<think>"
                            || trimmed == "</think>"
                        {
                            if trimmed == "</think>" || trimmed.is_empty() {
                                // Prompt echo ends after the assistant prefill block
                                if trimmed.is_empty() {
                                    skipping_prompt_echo = false;
                                }
                            }
                            line_buf.clear();
                            continue;
                        }
                        skipping_prompt_echo = false;
                    }
                    if trimmed.starts_with("[ Prompt:")
                        || trimmed.starts_with("Exiting...")
                        || (seen_generation && trimmed == ">")
                    {
                        return;
                    }
                    if is_llama_cli_banner_line(trimmed) {
                        line_buf.clear();
                        continue;
                    }
                    if let Some(rest) = trimmed.strip_prefix("<audit>") {
                        let stripped = rest.trim();
                        if !stripped.is_empty() {
                            seen_generation = true;
                            let _ = tx.blocking_send(format!("{stripped}\n"));
                        }
                        line_buf.clear();
                        continue;
                    }
                    if !line_buf.is_empty() {
                        seen_generation = true;
                        if tx.blocking_send(format!("{line_buf}\n")).is_err() {
                            return;
                        }
                    }
                } else if tx.blocking_send("\n".to_string()).is_err() {
                    return;
                }
                line_buf.clear();
                line_flushed = false;
                continue;
            }

            line_buf.push(ch);
            if line_flushed {
                let mut s = String::with_capacity(4);
                s.push(ch);
                if tx.blocking_send(s).is_err() {
                    return;
                }
                continue;
            }

            if skipping_prompt_echo || !seen_generation {
                // Buffer full lines until llama-cli's startup banner & prompt echo finish.
                continue;
            }

            let trimmed = line_buf.trim_start();
            let could_be_marker = trimmed.is_empty()
                || STOP_PREFIXES
                    .iter()
                    .any(|p| p.starts_with(trimmed) || trimmed.starts_with(p));
            if !could_be_marker {
                seen_generation = true;
                if tx.blocking_send(std::mem::take(&mut line_buf)).is_err() {
                    return;
                }
                line_flushed = true;
            }
        }
    }

    if !line_flushed && !line_buf.is_empty() && !skipping_prompt_echo {
        let trimmed = line_buf.trim();
        if !trimmed.starts_with("[ Prompt:")
            && !trimmed.starts_with("Exiting...")
            && trimmed != ">"
            && !is_llama_cli_banner_line(trimmed)
        {
            let _ = tx.blocking_send(line_buf);
        }
    }
}

#[derive(Clone)]
pub struct AstEngine {
    bundle: Arc<Mutex<Option<ModelBundle>>>,
    model_path: PathBuf,
    tokenizer_path: PathBuf,
    is_skate: bool,
    is_manta: bool,
    is_beluga: bool,
    is_blue: bool,
    is_cheetah: bool,
    is_tiger: bool,
    is_fox: bool,
    is_rabbit: bool,
    is_hydra: bool,
    device_pref: DevicePreference,
}

#[deprecated(note = "RayEngine has been renamed to AstEngine")]
pub type RayEngine = AstEngine;

impl AstEngine {
    pub fn model_path(&self) -> &std::path::Path {
        &self.model_path
    }

    pub fn tokenizer_path(&self) -> &std::path::Path {
        &self.tokenizer_path
    }

    pub fn new() -> Result<Self> {
        Self::for_model("blue")
    }

    pub fn for_model(model_name: &str) -> Result<Self> {
        Self::for_model_with_device(model_name, DevicePreference::Auto)
    }

    pub fn for_model_with_device(model_name: &str, device_pref: DevicePreference) -> Result<Self> {
        let (model_path, tokenizer_path) = Self::find_or_pull_model_paths(model_name)?;
        let lowered = model_name.trim().to_ascii_lowercase();
        let is_skate = matches!(lowered.as_str(), "skate" | "nio-skate");
        let is_manta = matches!(lowered.as_str(), "manta" | "nio-manta")
            || model_path.to_string_lossy().contains("manta");
        let is_beluga = matches!(lowered.as_str(), "beluga" | "nio-beluga")
            || model_path.to_string_lossy().contains("beluga");
        let is_blue = matches!(lowered.as_str(), "blue" | "nio-blue")
            || model_path.to_string_lossy().contains("blue");
        let is_cheetah = matches!(lowered.as_str(), "cheetah" | "nio-cheetah")
            || model_path.to_string_lossy().contains("cheetah");
        let is_rabbit = matches!(lowered.as_str(), "rabbit" | "nio-rabbit");
        let is_fox = matches!(lowered.as_str(), "fox" | "nio-fox");
        let is_hydra = matches!(
            lowered.as_str(),
            "hydra"
                | "nio-hydra"
                | "hydra-kernel"
                | "nio-hydra-kernel"
                | "hydra-max"
                | "hydra-ultra"
        ) || model_path.to_string_lossy().contains("hydra");
        let is_tiger = (matches!(lowered.as_str(), "tiger" | "nio-tiger")
            || model_path.to_string_lossy().contains("tiger"))
            && !is_rabbit
            && !is_fox
            && !is_hydra;
        Ok(Self {
            bundle: Arc::new(Mutex::new(None)),
            model_path,
            tokenizer_path,
            is_skate,
            is_manta,
            is_beluga,
            is_blue,
            is_cheetah,
            is_tiger,
            is_fox,
            is_rabbit,
            is_hydra,
            device_pref,
        })
    }

    pub fn active_device(&self) -> ActiveDevice {
        ActiveDevice::detect(self.device_pref)
    }

    fn gpu_runner_path(&self) -> Option<PathBuf> {
        if self.device_pref == DevicePreference::Cpu {
            return None;
        }
        if self.device_pref == DevicePreference::Gpu || self.active_device().is_gpu() {
            runner_installer::find_or_download_gpu_runner()
        } else {
            runner_installer::find_existing_runner()
        }
    }

    pub fn set_device_preference(&mut self, pref: DevicePreference) {
        self.device_pref = pref;
    }

    pub fn from_paths(model_path: PathBuf, tokenizer_path: PathBuf) -> Self {
        let p_str = model_path.to_string_lossy();
        let is_skate = p_str.contains("skate");
        let is_manta = p_str.contains("manta");
        let is_beluga = p_str.contains("beluga");
        let is_blue = p_str.contains("blue");
        let is_cheetah = p_str.contains("cheetah");
        let is_rabbit = p_str.contains("rabbit");
        let is_fox = p_str.contains("fox");
        let is_hydra = p_str.contains("hydra");
        let is_tiger = (p_str.contains("tiger")
            || p_str.contains("mink")
            || p_str.contains("owl")
            || p_str.contains("rhino")
            || p_str.contains("orca"))
            && !is_rabbit
            && !is_fox
            && !is_hydra;
        Self {
            bundle: Arc::new(Mutex::new(None)),
            model_path,
            tokenizer_path,
            is_skate,
            is_manta,
            is_beluga,
            is_blue,
            is_cheetah,
            is_tiger,
            is_fox,
            is_rabbit,
            is_hydra,
            device_pref: DevicePreference::Auto,
        }
    }

    pub fn is_available() -> bool {
        Self::find_model_paths().is_ok()
    }

    pub fn is_model_available(model_name: &str) -> bool {
        Self::find_model_paths_for(model_name).is_ok()
    }

    pub fn find_or_pull_model_paths(model_name: &str) -> Result<(PathBuf, PathBuf)> {
        if matches!(
            model_name.trim().to_ascii_lowercase().as_str(),
            "skate" | "nio-skate"
        ) && std::env::var_os("NIOXS_SKATE_MODEL").is_some()
        {
            return Self::find_model_paths_for(model_name);
        }
        if let Ok(paths) = Self::find_model_paths_for(model_name) {
            return Ok(paths);
        }

        let lowered = model_name.trim().to_ascii_lowercase();
        let normalized = match lowered.as_str() {
            "viper" | "nio-viper" => "nio-viper",
            "ray" | "nio-ray" => "nio-ray",
            "manta" | "nio-manta" => "nio-manta",
            "cuda" | "nio-cuda" => "nio-cuda",
            "beluga" | "nio-beluga" => "nio-beluga",
            "blue" | "nio-blue" => "blue",
            "cheetah" | "nio-cheetah" => "cheetah",
            "tiger" | "nio-tiger" => "tiger",
            "fox" | "nio-fox" => "fox",
            "rabbit" | "nio-rabbit" => "rabbit",
            "hydra" | "nio-hydra" => "hydra",
            "hydra-kernel" | "nio-hydra-kernel" => "hydra-kernel",
            "hydra-max" => "hydra-max",
            "hydra-ultra" => "hydra-ultra",
            "orca-xxs" | "orca_xxs" => "orca-xxs",
            other => other,
        };

        // Try pulling via nioxs_artifacts with auto_yes = true when invoked programmatically
        if let Ok(model_path) = nioxs_artifacts::prompt_and_pull_if_needed(normalized, true) {
            let tokenizer_path = Self::tokenizer_for_model(&model_path);
            if tokenizer_path.is_file() {
                return Ok((model_path, tokenizer_path));
            }
        }

        Self::find_model_paths_for(model_name)
    }

    pub fn find_model_paths() -> Result<(PathBuf, PathBuf)> {
        Self::find_model_paths_for("nio-ray")
    }

    pub fn find_model_paths_for(model_name: &str) -> Result<(PathBuf, PathBuf)> {
        let normalized = model_name.trim().to_ascii_lowercase();
        let target_candidates: &[&str] = match normalized.as_str() {
            "skate" | "nio-skate" => &[
                "skate.vmicrolm-vector.gguf",
                "nio-skate.vmicrolm-vector.gguf",
            ],
            "beluga" | "nio-beluga" => &[
                "beluga.vmicrolm-vector.gguf",
                "nio-beluga.vmicrolm-vector.gguf",
            ],
            "blue" | "nio-blue" => &["blue.vmicrolm-reflex.gguf", "nio-blue.vmicrolm-reflex.gguf"],
            "cheetah" | "nio-cheetah" => &[
                "cheetah.1.5b-q4km.gguf",
                "cheetah.vmicrolm-sprinter.gguf",
                "nio-cheetah.1.5b-q4km.gguf",
            ],
            "tiger" | "nio-tiger" => &[
                "tiger.3b-q4km.gguf",
                "tiger.vmicrolm-vibe.gguf",
                "nio-tiger.3b-q4km.gguf",
            ],
            "fox" | "nio-fox" => &[
                "fox.3b-q4km.gguf",
                "fox.vmicrolm-mentor.gguf",
                "nio-fox.3b-q4km.gguf",
            ],
            "rabbit" | "nio-rabbit" => &[
                "rabbit.3b-q4km.gguf",
                "rabbit.vmicrolm-detective.gguf",
                "nio-rabbit.3b-q4km.gguf",
            ],
            "hydra" | "nio-hydra" | "hydra-max" | "hydra-ultra" => &[
                "hydra-anchor-0.5b.iq4nl.gguf",
                "hydra-anchor-0.5b.q4km.gguf",
                "anchor-base.0.5b.q4km.gguf",
                "hydra-anchor.q4km.gguf",
            ],
            "hydra-kernel" | "nio-hydra-kernel" => &["hydra-kernel-0.5b.q4km.gguf"],
            "viper" | "nio-viper" => &[
                "nio-viper.Q4_0.gguf",
                "nio-viper-ast-32k.Q4_0.gguf",
                "nio-viper-ast.Q4_0.gguf",
                "nio-viper.Q4_K_M.gguf",
            ],
            "manta" | "nio-manta" => &[
                "manta.vmicrolm-vector.gguf",
                "nio-manta.vmicrolm-vector.gguf",
                "manta.Q4_0.gguf",
                "nio-manta-ast.Q4_0.gguf",
                "nio-manta.Q4_K_M.gguf",
                "nio-manta.Q4_0.gguf",
                "niomanta_int8.onnx",
                "nio-manta.onnx",
            ],
            "cuda" | "nio-cuda" => &[
                "nio-cuda-ast.Q4_0.gguf",
                "nio-cuda.Q4_K_M.gguf",
                "nio-cuda.Q4_0.gguf",
            ],
            "orca-xxs" | "orca_xxs" => &["orca-xxs-70m-q8_0.gguf", "orca-xxs-70m-q4_k_m.gguf"],
            "rhino" | "rhino-pro" => &[
                "rhino-lead-1.7b-q4_k_m.gguf",
                "rhino-think-1.7b-q4_k_m.gguf",
                "rhino-code-1.7b-q4_k_m.gguf",
            ],
            "rhino-flash" | "rhino-pro-flash" => &[
                "rhino-lead-0.6b-q4_k_m.gguf",
                "rhino-lead-1.7b-q4_k_m.gguf",
                "rhino-think-1.7b-q4_k_m.gguf",
            ],
            "rhino-max" | "rhino-pro-max" => &[
                "rhino-lead-4b-q4_k_m.gguf",
                "rhino-think-4b-q4_k_m.gguf",
                "rhino-lead-1.7b-q4_k_m.gguf",
            ],
            "mink" | "mink-1.5b" => &[
                "mink-builder-1.5b-q4_k_m.gguf",
                "mink-scout-0.5b-q4_k_m.gguf",
            ],
            "mink-s" => &[
                "mink-s-reflex-0.5b-iq3_xxs.gguf",
                "mink-scout-0.5b-q4_k_m.gguf",
            ],
            "mink-xs" => &[
                "mink-xs-builder-135m-q4_k_m.gguf",
                "mink-xs-scout-135m-q4_k_m.gguf",
            ],
            "mink-pro-3b" => &["mink-pro-3b-q4_k_m.gguf"],
            "owl" | "owl-xs" => &["owl-0.5b-q4_k_m.gguf", "owl-xs-135m-q4_k_m.gguf"],
            _ => &[
                "nio-ray-ast.Q4_0.gguf",
                "nio-ray-moe.Q4_K_M.gguf",
                "nio-ray-dev.Q4_K_M.gguf",
                "nio-ray.Q4_K_M.gguf",
            ],
        };

        let model_override = match normalized.as_str() {
            "skate" | "nio-skate" => Some("NIOXS_SKATE_MODEL"),
            "beluga" | "nio-beluga" => Some("NIOXS_BELUGA_MODEL"),
            "blue" | "nio-blue" => Some("NIOXS_BLUE_MODEL"),
            "ray" | "nio-ray" => Some("NIOXS_RAY_MODEL"),
            _ => None,
        };
        if let Some(variable) = model_override {
            if let Ok(model) = std::env::var(variable) {
                let model = PathBuf::from(model);
                let tokenizer = if variable == "NIOXS_SKATE_MODEL" {
                    std::env::var_os("NIOXS_SKATE_TOKENIZER")
                } else {
                    std::env::var_os("NIOXS_TOKENIZER")
                }
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    if variable == "NIOXS_SKATE_MODEL" {
                        model.with_file_name("skate-tokenizer.json")
                    } else {
                        Self::tokenizer_for_model(&model)
                    }
                });
                if model.is_file() && tokenizer.is_file() {
                    return Ok((model, tokenizer));
                }
                return Err(anyhow!(
                    "Configured model or matching tokenizer is missing: {:?}, {:?}",
                    model,
                    tokenizer
                ));
            }
        }

        let base_dir = nioxs_artifacts::resolve_models_dir();
        let home_dir = std::env::var("HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("/root"));
        let search_dirs = [
            base_dir.clone(),
            base_dir.join("anchors"),
            home_dir.join(".nioxs/anchors"),
            PathBuf::from("/root/.nioxs/anchors"),
            base_dir.join("hydra"),
            home_dir.join("nio-labs/nio-xs-models/models/hydra"),
            PathBuf::from("/home/mn/nio-labs/nio-xs-models/models/hydra"),
            PathBuf::from("/root/nio-labs/nio-xs-models/models/hydra"),
            PathBuf::from("models/hydra"),
            PathBuf::from("models"),
        ];
        for name in target_candidates {
            for dir in &search_dirs {
                let model = dir.join(name);
                let tokenizer = Self::tokenizer_for_model(&model);
                if model.is_file() && tokenizer.is_file() {
                    return Ok((model, tokenizer));
                }
            }
        }

        if matches!(normalized.as_str(), "blue" | "nio-blue") {
            Err(anyhow!(
                "Blue's model and tokenizer are not published in the configured artifact manifest yet"
            ))
        } else {
            Err(anyhow!(
                "Model '{model_name}' or tokenizer not found. Run 'nioxs pull {model_name}' to install it into ~/.nioxs/models/"
            ))
        }
    }

    fn tokenizer_for_model(model: &std::path::Path) -> PathBuf {
        if let Some(s) = model.file_name().and_then(|s| s.to_str()) {
            if s.contains("beluga") {
                let candidate1 = model.with_file_name("beluga-tokenizer.json");
                if candidate1.is_file() {
                    return candidate1;
                }
                let candidate2 = model.with_file_name("nio-beluga-tokenizer.json");
                if candidate2.is_file() {
                    return candidate2;
                }
            }
            if s.contains("blue") {
                let candidate1 = model.with_file_name("blue-tokenizer.json");
                if candidate1.is_file() {
                    return candidate1;
                }
                let candidate2 = model.with_file_name("nio-blue-tokenizer.json");
                if candidate2.is_file() {
                    return candidate2;
                }
            }
            if s.contains("rhino") {
                let cand = model.with_file_name("rhino-tokenizer.json");
                if cand.is_file() {
                    return cand;
                }
            }
            if s.contains("mink") {
                let cand = model.with_file_name("mink-tokenizer.json");
                if cand.is_file() {
                    return cand;
                }
                let fallback = model.with_file_name("orca-tokenizer.json");
                if fallback.is_file() {
                    return fallback;
                }
            }
            if s.contains("owl") {
                let cand = model.with_file_name("owl-tokenizer.json");
                if cand.is_file() {
                    return cand;
                }
                let fallback = model.with_file_name("orca-tokenizer.json");
                if fallback.is_file() {
                    return fallback;
                }
            }
            if s.contains("fin") || s.contains("hydra") {
                let home_dir = std::env::var("HOME")
                    .map(PathBuf::from)
                    .unwrap_or_else(|_| PathBuf::from("/root"));
                for cand in &[
                    model.with_file_name("hydra-tokenizer.json"),
                    model.with_file_name("tokenizer.json"),
                    model.with_file_name("cheetah-tokenizer.json"),
                    home_dir.join("nio-labs/nio-xs-models/models/hydra/tokenizer.json"),
                    PathBuf::from("/home/mn/nio-labs/nio-xs-models/models/hydra/tokenizer.json"),
                    PathBuf::from("/root/nio-labs/nio-xs-models/models/hydra/tokenizer.json"),
                    home_dir.join("nio-labs/nio-xs/models/tokenizer.json"),
                    PathBuf::from("/home/mn/nio-labs/nio-xs/models/tokenizer.json"),
                    PathBuf::from("/root/nio-labs/nio-xs/models/tokenizer.json"),
                    home_dir.join("nio-labs/nio-ideas/models/tokenizer.json"),
                    PathBuf::from("models/tokenizer.json"),
                ] {
                    if cand.is_file() {
                        return cand.clone();
                    }
                }
            }
            if s.contains("cheetah") {
                let candidate1 = model.with_file_name("cheetah-tokenizer.json");
                if candidate1.is_file() {
                    return candidate1;
                }
                let candidate2 = model.with_file_name("nio-cheetah-tokenizer.json");
                if candidate2.is_file() {
                    return candidate2;
                }
            }
            if s.contains("tiger") {
                let candidate1 = model.with_file_name("tiger-tokenizer.json");
                if candidate1.is_file() {
                    return candidate1;
                }
                let candidate2 = model.with_file_name("nio-tiger-tokenizer.json");
                if candidate2.is_file() {
                    return candidate2;
                }
            }
            if s.contains("fox") {
                let candidate1 = model.with_file_name("fox-tokenizer.json");
                if candidate1.is_file() {
                    return candidate1;
                }
                let candidate2 = model.with_file_name("tiger-tokenizer.json");
                if candidate2.is_file() {
                    return candidate2;
                }
            }
            if s.contains("rabbit") {
                let candidate1 = model.with_file_name("rabbit-tokenizer.json");
                if candidate1.is_file() {
                    return candidate1;
                }
                let candidate2 = model.with_file_name("tiger-tokenizer.json");
                if candidate2.is_file() {
                    return candidate2;
                }
            }
            if s.contains("manta") {
                let candidate1 = model.with_file_name("manta-tokenizer.json");
                if candidate1.is_file() {
                    return candidate1;
                }
                let candidate2 = model.with_file_name("nio-manta-tokenizer.json");
                if candidate2.is_file() {
                    return candidate2;
                }
            }
            if s.contains("viper") {
                let candidate1 = model.with_file_name("viper-tokenizer.json");
                if candidate1.is_file() {
                    return candidate1;
                }
                let candidate2 = model.with_file_name("nio-viper-tokenizer.json");
                if candidate2.is_file() {
                    return candidate2;
                }
            }
        }
        let name = match model.file_name().and_then(|s| s.to_str()) {
            Some(s) if s.contains("skate") => "skate-tokenizer.json",
            Some(s) if s.contains("beluga") => "beluga-tokenizer.json",
            Some(s) if s.contains("blue") => "blue-tokenizer.json",
            Some(s) if s.contains("fin") || s.contains("hydra") => "fin-tokenizer.json",
            Some("nio-ray-dev.Q4_K_M.gguf") => "nio-ray-dev-tokenizer.json",
            Some(s) if s.contains("viper") => "nio-viper-tokenizer.json",
            Some(s) if s.contains("cuda") => "nio-cuda-tokenizer.json",
            Some(s) if s.contains("orca-xxs") => "orca-xxs-tokenizer.json",
            Some(s) if s.contains("manta") => "manta-tokenizer.json",
            _ => "tokenizer.json",
        };
        let beside = model.with_file_name(name);
        if beside.is_file() {
            return beside;
        }

        beside
    }

    pub fn validate_tokenizer(tokenizer: &Tokenizer, tokens: &[String]) -> Result<()> {
        Self::validate_tokenizer_entries(tokenizer, tokens.len(), |id| {
            tokens.get(id).map(String::as_str)
        })
    }

    pub(crate) fn validate_tokenizer_entries<'a>(
        tokenizer: &Tokenizer,
        token_count: usize,
        token_at: impl Fn(usize) -> Option<&'a str>,
    ) -> Result<()> {
        // Qwen GGUFs define padded vocab sizes (e.g. 151936) while tokenizer.json has 151665
        let debug_mode =
            cfg!(debug_assertions) || cfg!(test) || std::env::var_os("NIOXS_DEBUG").is_some();
        if !debug_mode {
            let vocab_size = tokenizer.get_vocab_size(true);
            if vocab_size > token_count {
                return Err(anyhow!(
                    "Tokenizer vocab size {} exceeds model vocab size {}",
                    vocab_size,
                    token_count
                ));
            }
            // Sentinel check: index 0 and a sample landmark token
            if let Some(expected_token) = token_at(0) {
                if !expected_token.starts_with("[PAD")
                    && tokenizer.token_to_id(expected_token) != Some(0)
                {
                    return Err(anyhow!(
                        "Tokenizer mismatch at token ID 0 ({expected_token})"
                    ));
                }
            }
            return Ok(());
        }

        let vocab = tokenizer.get_vocab(true);
        for (token, id) in &vocab {
            let expected = token_at(*id as usize);
            if expected != Some(token.as_str()) {
                return Err(anyhow!(
                    "Tokenizer mismatch at token ID {id}: {token:?}. Use the tokenizer shipped for this model variant."
                ));
            }
        }
        for id in 0..token_count {
            let token = token_at(id)
                .ok_or_else(|| anyhow!("model tokenizer metadata has no string at ID {id}"))?;
            // Full-vocabulary Qwen GGUFs contain unused padding entries.
            if !token.starts_with("[PAD") && vocab.get(token).copied() != Some(id as u32) {
                return Err(anyhow!(
                    "Tokenizer is missing model token {token:?} at ID {id}"
                ));
            }
        }
        Ok(())
    }

    pub fn is_vector_runtime(&self) -> bool {
        false
    }

    pub async fn ensure_loaded(&self) -> Result<()> {
        if self.is_vector_runtime() {
            if !self.model_path.is_file() {
                return Err(anyhow!(
                    "Vector model file not found at {:?}",
                    self.model_path
                ));
            }
            return Ok(());
        }

        let mut guard = self.bundle.lock().await;
        if guard.is_some() {
            return Ok(());
        }

        let model_path = self.model_path.clone();
        let tokenizer_path = self.tokenizer_path.clone();
        let is_skate = self.is_skate;
        let is_manta = self.is_manta;
        let is_beluga = self.is_beluga;
        let is_blue = self.is_blue;
        let is_cheetah = self.is_cheetah;
        let is_tiger = self.is_tiger;
        let is_fox = self.is_fox;
        let is_rabbit = self.is_rabbit;
        let is_hydra = self.is_hydra;
        let mut policy = decoding::DecodingPolicy::for_model(
            is_skate, is_manta, is_beluga, is_blue, is_cheetah, is_tiger, is_fox, is_rabbit,
            is_hydra,
        );
        if model_path.to_string_lossy().contains("orca-xxs") {
            policy.repeat_penalty = 1.15;
        }

        // The native fallback must use CPU residency settings. Hardware probing
        // cannot enable GPU execution when the external runner is unavailable.
        let active_dev = if self.gpu_runner_path().is_some() {
            self.active_device()
        } else {
            ActiveDevice::Cpu
        };

        let mut load_status = LoadingStatus::start(&model_path);

        let bundle = tokio::task::spawn_blocking(move || -> Result<ModelBundle> {
            let device = Device::Cpu;
            let (tok_res, engine_res) = std::thread::scope(|s| {
                let tok_handle = s.spawn(|| load_cached_tokenizer(&tokenizer_path));
                let eng_res = AstMicroEngine::new(&model_path).map_err(|e| {
                    anyhow!("Failed loading AST-Micro engine for {:?}: {e}", model_path)
                });
                let tok_res = tok_handle
                    .join()
                    .unwrap_or_else(|_| Err(anyhow!("Tokenizer loader thread panicked")));
                (tok_res, eng_res)
            });
            let tokenizer = tok_res?;
            let mut engine = engine_res?;
            engine
                .validate_tokenizer(&tokenizer)
                .map_err(|e| anyhow!("Tokenizer does not match model: {e}"))?;

            engine.set_suppressed_tokens(policy.suppressed.iter().copied());
            engine.set_sampling(0.0, 1.0, policy.repeat_penalty, policy.history_window);
            if is_beluga {
                let gpu_layers = active_dev.recommended_gpu_layers(28);
                if gpu_layers > 0 && std::env::var_os("NIOXS_LOW_RAM").is_none() {
                    engine.set_resident_layers(gpu_layers);
                    engine.set_rolling_window(gpu_layers.max(4));
                } else {
                    let resident = std::env::var("NIOXS_BELUGA_RESIDENT_LAYERS")
                        .ok()
                        .and_then(|value| value.parse::<usize>().ok())
                        .unwrap_or(0)
                        .min(engine.block_count);
                    let window =
                        layer_setting("NIOXS_BELUGA_ROLLING_WINDOW", 1, engine.block_count);
                    engine.set_resident_layers(resident);
                    engine.set_rolling_window(window);
                }
            } else if is_blue {
                let gpu_layers = active_dev.recommended_gpu_layers(32);
                if gpu_layers > 0 && std::env::var_os("NIOXS_LOW_RAM").is_none() {
                    engine.set_resident_layers(gpu_layers);
                    engine.set_rolling_window(gpu_layers.max(4));
                } else {
                    let resident = std::env::var("NIOXS_BLUE_RESIDENT_LAYERS")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(2)
                        .min(engine.block_count);
                    let window = if resident >= engine.block_count {
                        engine.block_count
                    } else {
                        layer_setting("NIOXS_BLUE_ROLLING_WINDOW", 2, engine.block_count)
                    };
                    engine.set_resident_layers(resident);
                    engine.set_rolling_window(window);
                }
            } else if is_cheetah {
                let gpu_layers = active_dev.recommended_gpu_layers(28);
                if gpu_layers > 0 && std::env::var_os("NIOXS_LOW_RAM").is_none() {
                    engine.set_resident_layers(gpu_layers);
                    engine.set_rolling_window(gpu_layers.max(4));
                } else {
                    let resident = std::env::var("NIOXS_CHEETAH_RESIDENT_LAYERS")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(16)
                        .min(engine.block_count);
                    let window =
                        layer_setting("NIOXS_CHEETAH_ROLLING_WINDOW", 18, engine.block_count);
                    engine.set_resident_layers(resident);
                    engine.set_rolling_window(window);
                }
            } else if is_tiger || is_fox || is_rabbit {
                let gpu_layers = active_dev.recommended_gpu_layers(36);
                if gpu_layers > 0 && std::env::var_os("NIOXS_LOW_RAM").is_none() {
                    engine.set_resident_layers(gpu_layers);
                    engine.set_rolling_window(gpu_layers.max(4));
                } else {
                    let resident = std::env::var("NIOXS_TIGER_RESIDENT_LAYERS")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(2)
                        .min(engine.block_count);
                    let window = if resident >= engine.block_count {
                        engine.block_count
                    } else {
                        layer_setting("NIOXS_TIGER_ROLLING_WINDOW", 4, engine.block_count)
                    };
                    engine.set_resident_layers(resident);
                    engine.set_rolling_window(window);
                }
            } else if is_hydra {
                let gpu_layers = active_dev.recommended_gpu_layers(engine.block_count);
                if gpu_layers > 0 && std::env::var_os("NIOXS_LOW_RAM").is_none() {
                    engine.set_resident_layers(gpu_layers);
                    engine.set_rolling_window(gpu_layers.max(4));
                } else {
                    let resident = engine.block_count;
                    engine.set_resident_layers(resident);
                    engine.set_rolling_window(resident);
                }
            } else if std::env::var_os("NIOXS_LOW_RAM").is_none() {
                let resident = engine.block_count;
                engine.set_resident_layers(resident);
                engine.set_rolling_window(resident);
            }

            // Immediately park worker threads so nioxs sits at 0.0% CPU when idle
            engine.park();

            Ok(ModelBundle {
                engine,
                tokenizer,
                device,
                cached_prefix: Vec::new(),
            })
        })
        .await
        .map_err(|e| anyhow!("Task spawn join error: {e}"))??;

        load_status.finish();

        *guard = Some(bundle);
        Ok(())
    }

    pub fn find_candidate_ngram(context: &[u32], ngram_len: usize) -> Option<u32> {
        if context.len() < ngram_len + 1 {
            return None;
        }
        let query = &context[context.len() - ngram_len..];
        let search_limit = context.len() - ngram_len;
        for i in (0..search_limit).rev() {
            if context[i..].starts_with(query) {
                let match_idx = i + ngram_len;
                if match_idx < search_limit {
                    return Some(context[match_idx]);
                }
            }
        }
        None
    }

    pub fn format_prompt_for_engine(&self, raw_prompt: &str) -> Result<String> {
        Ok(if raw_prompt.contains("<|im_start|>") {
            raw_prompt.to_string()
        } else if self.model_path.to_string_lossy().contains("viper") {
            #[cfg(target_os = "windows")]
            let os_prefix = if !raw_prompt.to_ascii_lowercase().contains("powershell")
                && !raw_prompt.to_ascii_lowercase().contains("cmd")
            {
                "powershell "
            } else {
                ""
            };
            #[cfg(not(target_os = "windows"))]
            let os_prefix = "";

            let query = format!("{}{}", os_prefix, raw_prompt.trim());
            format!(
                "<|im_start|>system\nYou are NioViper, the terminal reflex oracle MicroLM.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                query
            )
        } else if self.is_beluga {
            format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                beluga_system(),
                raw_prompt.trim()
            )
        } else if self.is_blue {
            format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                blue_system(),
                raw_prompt.trim()
            )
        } else if self.is_hydra {
            format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                hydra_system(),
                raw_prompt.trim()
            )
        } else if self.is_cheetah {
            format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                cheetah_system(),
                raw_prompt.trim()
            )
        } else if self.is_rabbit {
            format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                rabbit_system(),
                raw_prompt.trim()
            )
        } else if self.is_fox {
            format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                fox_system(),
                raw_prompt.trim()
            )
        } else if self.is_tiger {
            format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                tiger_system(),
                raw_prompt.trim()
            )
        } else if self.is_skate {
            format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                skate_system()?,
                raw_prompt.trim()
            )
        } else if self.is_manta {
            format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                manta_system(false),
                raw_prompt.trim()
            )
        } else {
            Self::format_prompt(raw_prompt)
        })
    }

    pub fn format_prompt(raw_prompt: &str) -> String {
        if raw_prompt.contains("<|im_start|>") {
            raw_prompt.to_string()
        } else {
            format!(
                "<|im_start|>system\nYou are Nio, an AI coding assistant for the terminal. Answer directly, concisely, and helpfully. For casual greetings, reply warmly in one sentence.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                raw_prompt.trim()
            )
        }
    }

    pub async fn generate(
        &self,
        prompt: String,
        max_tokens: usize,
        temperature: f64,
        top_p: f64,
    ) -> Result<String> {
        let mut rx = self
            .generate_stream(prompt, max_tokens, temperature, top_p)
            .await?;
        let mut output = String::new();
        while let Some(chunk) = rx.recv().await {
            output.push_str(&chunk);
        }
        Ok(output)
    }

    pub async fn unload(&self) {
        let mut guard = self.bundle.lock().await;
        if let Some(mut bundle) = guard.take() {
            bundle.engine.evict_all();
            bundle.engine.park();
        }
    }

    /// Dynamically hot-swap an in-process LoRA adapter head (< 1ms switch time)
    /// keeping the base anchor resident in RAM.
    pub async fn attach_lora_head(&self, head_name_or_path: &str) -> Result<()> {
        let adapter = crate::lora::get_or_load_head(head_name_or_path)?;
        self.ensure_loaded().await?;
        let mut guard = self.bundle.lock().await;
        let bundle = guard
            .as_mut()
            .ok_or_else(|| anyhow!("Model bundle not loaded"))?;
        let is_same = bundle.engine.active_lora_id() == Some(adapter.id.as_str());
        if !is_same {
            bundle.engine.attach_lora(adapter);
            bundle.engine.reset_cache();
            bundle.cached_prefix.clear();
        }
        Ok(())
    }

    /// Detach any active LoRA head, restoring pure base anchor execution.
    pub async fn detach_lora_head(&self) -> Result<()> {
        let mut guard = self.bundle.lock().await;
        if let Some(bundle) = guard.as_mut() {
            bundle.engine.detach_lora();
            bundle.engine.reset_cache();
            bundle.cached_prefix.clear();
        }
        Ok(())
    }

    /// Return the identifier of the currently attached LoRA head, if any.
    pub async fn active_lora_head(&self) -> Option<String> {
        let guard = self.bundle.lock().await;
        guard
            .as_ref()
            .and_then(|b| b.engine.active_lora_id().map(|s| s.to_string()))
    }

    pub async fn generate_stream(
        &self,
        prompt: String,
        max_tokens: usize,
        temperature: f64,
        top_p: f64,
    ) -> Result<mpsc::Receiver<String>> {
        self.generate_stream_with_policy(prompt, max_tokens, temperature, top_p, None, None, None)
            .await
    }

    pub async fn generate_stream_with_policy(
        &self,
        prompt: String,
        max_tokens: usize,
        temperature: f64,
        top_p: f64,
        repeat_penalty: Option<f32>,
        history_window: Option<usize>,
        suppressed_tokens: Option<Vec<u32>>,
    ) -> Result<mpsc::Receiver<String>> {
        let speculation_var = if self.is_blue {
            "NIOXS_BLUE_SPECULATION"
        } else if self.is_cheetah {
            "NIOXS_CHEETAH_SPECULATION"
        } else if self.is_hydra {
            "NIOXS_HYDRA_SPECULATION"
        } else {
            "NIOXS_SPECULATION"
        };
        let speculation_mode = match std::env::var(speculation_var).as_deref() {
            Ok("off") => speculation::Mode::Off,
            Ok("on") => speculation::Mode::On,
            Ok("adaptive") => speculation::Mode::Adaptive,
            Err(_) => {
                if self.is_hydra {
                    speculation::Mode::On
                } else {
                    speculation::Mode::Adaptive
                }
            }
            Ok(value) => {
                return Err(anyhow!(
                    "Invalid {speculation_var}={value:?}; use on, off, or adaptive"
                ));
            }
        };
        let prompt = self.format_prompt_for_engine(&prompt)?;
        let runner_bin_opt = (self.device_pref != DevicePreference::Cpu)
            .then(|| self.gpu_runner_path())
            .flatten();

        // Native vocabulary selection is greedy. Use that same policy for the
        // external runner instead of silently switching to stochastic decoding.
        let mut policy = decoding::DecodingPolicy::for_model(
            self.is_skate,
            self.is_manta,
            self.is_beluga,
            self.is_blue,
            self.is_cheetah,
            self.is_tiger,
            self.is_fox,
            self.is_rabbit,
            self.is_hydra,
        );
        if self.model_path.to_string_lossy().contains("orca-xxs") {
            policy.repeat_penalty = 1.15;
        }
        if let Some(rp) = repeat_penalty {
            policy.repeat_penalty = rp;
        }
        if let Some(hw) = history_window {
            policy.history_window = hw;
        }

        let (prompt_tokens, context_limit, total_layers, active_lora_id, active_lora_path) =
            if runner_bin_opt.is_some() {
                let maybe_loaded = {
                    let guard = self.bundle.lock().await;
                    if let Some(bundle) = guard.as_ref() {
                        let tokens = bundle
                            .tokenizer
                            .encode(prompt.as_str(), false)
                            .map_err(|e| anyhow!("Tokenizer error: {e}"))?
                            .get_ids()
                            .to_vec();
                        Some((
                            tokens,
                            bundle.engine.context_length(),
                            bundle.engine.block_count,
                            bundle.engine.active_lora_id().map(|s| s.to_string()),
                            bundle.engine.active_lora_path().map(|p| p.to_path_buf()),
                        ))
                    } else {
                        None
                    }
                };
                if let Some(loaded) = maybe_loaded {
                    loaded
                } else {
                    // Avoid loading AstMicroEngine into RAM when spawning the external runner.
                    let model_path = self.model_path.clone();
                    let tokenizer_path = self.tokenizer_path.clone();
                    let prompt_clone = prompt.clone();
                    tokio::task::spawn_blocking(move || -> Result<_> {
                        let (context_limit, total_layers) = read_runner_gguf_metadata(&model_path)?;
                        let tokens = if !prompt_clone.is_empty()
                            && prompt_clone
                                .len()
                                .saturating_add(max_tokens)
                                .saturating_add(64)
                                <= context_limit
                        {
                            // UTF-8 byte length is a strict upper bound on BPE token count,
                            // avoiding an 11 MB JSON parse when delegating to the external runner.
                            vec![0u32; prompt_clone.len()]
                        } else {
                            let tokenizer = load_cached_tokenizer(&tokenizer_path)?;
                            tokenizer
                                .encode(prompt_clone.as_str(), false)
                                .map_err(|e| anyhow!("Tokenizer error: {e}"))?
                                .get_ids()
                                .to_vec()
                        };
                        Ok((tokens, context_limit, total_layers, None, None))
                    })
                    .await??
                }
            } else {
                self.ensure_loaded().await?;
                let guard = self.bundle.lock().await;
                let bundle = guard
                    .as_ref()
                    .ok_or_else(|| anyhow!("Model bundle not loaded"))?;
                let tokens = bundle
                    .tokenizer
                    .encode(prompt.as_str(), false)
                    .map_err(|e| anyhow!("Tokenizer error: {e}"))?
                    .get_ids()
                    .to_vec();
                (
                    tokens,
                    bundle.engine.context_length(),
                    bundle.engine.block_count,
                    bundle.engine.active_lora_id().map(|s| s.to_string()),
                    bundle.engine.active_lora_path().map(|p| p.to_path_buf()),
                )
            };
        let max_tokens = output_budget(prompt_tokens.len(), context_limit, max_tokens)?;
        let (tx, rx) = mpsc::channel(64);

        if let Some(runner_bin) = runner_bin_opt {
            let active_dev = self.active_device();
            let wants_runner = true;
            if wants_runner {
                let model_path = self.model_path.clone();
                // Dynamically size context for single-turn runner calls so models with large
                // GGUF context_length (e.g. 32K–40K) don't allocate multi-GB KV caches on short prompts.
                let min_ctx = if model_path.to_string_lossy().contains("-lead")
                    || model_path.to_string_lossy().contains("-scout")
                {
                    512
                } else {
                    2048
                };
                let needed_ctx = prompt_tokens
                    .len()
                    .saturating_add(max_tokens)
                    .saturating_add(256)
                    .next_power_of_two()
                    .clamp(min_ctx, context_limit);
                let context_size = needed_ctx.to_string();
                let gpu_layers = if active_dev.is_gpu() {
                    active_dev.recommended_gpu_layers(total_layers)
                } else if self.device_pref == DevicePreference::Gpu {
                    total_layers
                } else {
                    0
                };
                let ngl_arg = gpu_layers.to_string();
                static HARDWARE_LOGGED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if std::env::var_os("NIOXS_VERBOSE").is_some()
                    && !HARDWARE_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed)
                {
                    if active_dev.is_gpu() || self.device_pref == DevicePreference::Gpu {
                        eprintln!(
                            "[nioxs] Hardware: {} (offloading {}/{} layers to GPU)",
                            if active_dev.is_gpu() {
                                active_dev.name()
                            } else {
                                "GPU Runner"
                            },
                            gpu_layers,
                            total_layers
                        );
                    } else {
                        eprintln!(
                            "[nioxs] Hardware: High-Throughput Runner (SIMD AVX2 acceleration)"
                        );
                    }
                }

                let runner_suppressed = suppressed_tokens.clone();
                tokio::task::spawn_blocking(move || {
                    let threads = std::env::var("NIOXS_THREADS")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .filter(|&n| n > 0)
                        .unwrap_or_else(|| {
                            std::thread::available_parallelism()
                                .map(|n| n.get().min(6))
                                .unwrap_or(4)
                        });
                    let mut cmd = std::process::Command::new(&runner_bin);
                    cmd.args([
                        "-m",
                        model_path.to_str().unwrap_or_default(),
                        "-p",
                        &prompt,
                        "-n",
                        &max_tokens.to_string(),
                        "-c",
                        &context_size,
                        "-t",
                        &threads.to_string(),
                        "-ngl",
                        &ngl_arg,
                        "--no-display-prompt",
                        "--simple-io",
                        "-st",
                        "--log-disable",
                        "--no-warmup",
                        "--repeat-penalty",
                        "1.15",
                    ]);
                    let resolved_lora_dir = active_lora_path.or_else(|| {
                        active_lora_id
                            .as_deref()
                            .and_then(crate::lora::resolve_head_path)
                    });
                    if let Some(head_dir) = resolved_lora_dir {
                        if let Some(gguf_adapter) = crate::lora::ensure_gguf_adapter_file(&head_dir)
                        {
                            let scale_opt = std::env::var("NIOXS_LORA_SCALE")
                                .ok()
                                .and_then(|s| s.trim().parse::<f32>().ok())
                                .filter(|&v| v > 0.0 && (v - 1.0).abs() > 1e-4);
                            if let Some(scale) = scale_opt {
                                cmd.arg("--lora-scaled");
                                cmd.arg(gguf_adapter.to_str().unwrap_or_default());
                                cmd.arg(format!("{scale:.3}"));
                            } else {
                                cmd.arg("--lora");
                                cmd.arg(gguf_adapter.to_str().unwrap_or_default());
                            }
                        }
                    }
                    cmd.args(policy.runner_args_with_sampling(temperature, top_p));
                    if let Some(tokens) = runner_suppressed {
                        for token in tokens {
                            cmd.args(["--logit-bias", &format!("{token}-inf")]);
                        }
                    }
                    if let Some(lib_dir) = runner_bin.parent().filter(|p| !p.as_os_str().is_empty())
                    {
                        let existing = std::env::var_os("LD_LIBRARY_PATH").unwrap_or_default();
                        let mut paths = vec![lib_dir.to_path_buf()];
                        paths.extend(std::env::split_paths(&existing));
                        if let Ok(joined) = std::env::join_paths(paths) {
                            cmd.env("LD_LIBRARY_PATH", joined);
                        }
                    }
                    let stderr_cfg = if std::env::var_os("NIOXS_DEBUG").is_some() {
                        std::process::Stdio::inherit()
                    } else {
                        std::process::Stdio::null()
                    };
                    cmd.stdin(std::process::Stdio::null());
                    cmd.stdout(std::process::Stdio::piped());
                    cmd.stderr(stderr_cfg);

                    let mut load_status = LoadingStatus::start(&model_path);
                    match cmd.spawn() {
                        Ok(mut child) => {
                            if let Some(stdout) = child.stdout.take() {
                                stream_runner_stdout(stdout, &tx, Some(&mut load_status));
                            }
                            load_status.finish();
                            if tx.is_closed() {
                                let _ = child.kill();
                            }
                            let _ = child.wait();
                        }
                        Err(e) => {
                            load_status.finish();
                            if std::env::var_os("NIOXS_DEBUG").is_some() {
                                eprintln!("[nioxs-engine] failed to spawn runner: {e}");
                            }
                        }
                    }
                });
                return Ok(rx);
            }
        }

        if self.is_vector_runtime() {
            let model_path = self.model_path.clone();
            tokio::task::spawn_blocking(move || {
                let runner_bin = std::env::var_os("NIOXS_LLAMA_CLI")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from("llama-cli"));

                let mut cmd = std::process::Command::new(&runner_bin);
                cmd.args([
                    "-m",
                    model_path.to_str().unwrap_or_default(),
                    "-p",
                    &prompt,
                    "-n",
                    &max_tokens.to_string(),
                    "-c",
                    &context_limit.to_string(),
                    "-t",
                    "2",
                    "-st",
                    "--no-display-prompt",
                    "--simple-io",
                ]);
                cmd.args(policy.runner_args());
                if let Some(lib_dir) = runner_bin.parent().filter(|p| !p.as_os_str().is_empty()) {
                    let existing = std::env::var_os("LD_LIBRARY_PATH").unwrap_or_default();
                    let mut paths = vec![lib_dir.to_path_buf()];
                    paths.extend(std::env::split_paths(&existing));
                    if let Ok(joined) = std::env::join_paths(paths) {
                        cmd.env("LD_LIBRARY_PATH", joined);
                    }
                }
                cmd.stdin(std::process::Stdio::null());
                cmd.stdout(std::process::Stdio::piped());
                cmd.stderr(std::process::Stdio::null());

                if let Ok(mut child) = cmd.spawn() {
                    if let Some(stdout) = child.stdout.take() {
                        use std::io::{BufRead, BufReader};
                        let reader = BufReader::new(stdout);
                        let mut assistant_started = false;
                        for line in reader.lines().flatten() {
                            if line.contains("<|im_start|>assistant") {
                                assistant_started = true;
                                continue;
                            }
                            if assistant_started {
                                let trimmed = line.trim();
                                if trimmed.starts_with("[ Prompt:") || trimmed == "Exiting..." {
                                    break;
                                }
                                if !line.is_empty() && !trimmed.contains("<|im_end|>") {
                                    let _ = tx.blocking_send(format!("{line}\n"));
                                }
                            } else if line.starts_with('>') && !line.contains("<|im_start|>") {
                                assistant_started = true;
                            }
                        }
                    }
                    let _ = child.wait();
                }
            });
            return Ok(rx);
        }

        let bundle_arc = self.bundle.clone();
        let is_blue = self.is_blue;
        let report_stats =
            std::env::var_os("NIOXS_INFERENCE_STATS").as_deref() == Some(std::ffi::OsStr::new("1"));
        let stats_model = if self.is_hydra {
            "hydra"
        } else if self.is_rabbit {
            "rabbit"
        } else if self.is_fox {
            "fox"
        } else if self.is_cheetah {
            "cheetah"
        } else if self.is_tiger {
            "tiger"
        } else if self.is_blue {
            "blue"
        } else if self.is_beluga {
            "beluga"
        } else if self.is_manta {
            "manta"
        } else if self.is_skate {
            "skate"
        } else {
            "other"
        };
        let model_tag = self
            .model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(stats_model)
            .to_string();
        tokio::task::spawn_blocking(move || {
            let mut guard = bundle_arc.blocking_lock();
            if tx.is_closed() {
                return;
            }
            let Some(bundle) = guard.as_mut() else {
                let _ = tx.blocking_send("Error: Model bundle not loaded".into());
                return;
            };

            let active_repeat_penalty = repeat_penalty.unwrap_or(policy.repeat_penalty);
            let active_history_window = history_window.unwrap_or(policy.history_window);
            bundle.engine.set_sampling(
                temperature as f32,
                top_p as f32,
                active_repeat_penalty,
                active_history_window,
            );
            if let Some(ref tokens) = suppressed_tokens {
                bundle.engine.set_suppressed_tokens(tokens.iter().copied());
            } else {
                bundle
                    .engine
                    .set_suppressed_tokens(policy.suppressed.iter().copied());
            }
            let mut sampling_history =
                prompt_tokens[prompt_tokens.len().saturating_sub(active_history_window)..].to_vec();

            if tx.is_closed() {
                return;
            }

            bundle.engine.unpark();

            let prefill_started = std::time::Instant::now();
            let disable_prefix_cache = std::env::var_os("NIOXS_DISABLE_PREFIX_CACHE").is_some();

            // Extract invariant system prompt prefix first so each model + system prompt
            // gets its own content-addressed disk cache instead of colliding on `prefix_other.bin`.
            let sys_text: Option<String> = if !disable_prefix_cache {
                let extracted = if let Some(idx) = prompt.find("<|im_end|>\n<|im_start|>user\n") {
                    Some(&prompt[..idx + "<|im_end|>\n<|im_start|>user\n".len()])
                } else if let Some(idx) = prompt.find("<|end|>\n<|user|>\n") {
                    Some(&prompt[..idx + "<|end|>\n<|user|>\n".len()])
                } else {
                    None
                };
                extracted
                    .map(|s| s.to_string())
                    .or_else(|| match stats_model {
                        "hydra" => Some(format!(
                            "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n",
                            hydra_system()
                        )),
                        "cheetah" => Some(format!(
                            "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n",
                            cheetah_system()
                        )),
                        "tiger" => Some(format!(
                            "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n",
                            tiger_system()
                        )),
                        "fox" => Some(format!(
                            "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n",
                            fox_system()
                        )),
                        "rabbit" => Some(format!(
                            "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n",
                            rabbit_system()
                        )),
                        "blue" => Some(format!("<|system|>\n{}<|end|>\n<|user|>\n", blue_system())),
                        _ => None,
                    })
            } else {
                None
            };

            let sys_hash = sys_text.as_deref().map_or(0u64, |t| {
                let mut h: u64 = 0xcbf29ce484222325;
                for &b in t.as_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
                h
            });
            let prefix_key = if let Some(head_id) = bundle.engine.active_lora_id() {
                format!("{model_tag}_{head_id}_{sys_hash:016x}")
            } else {
                format!("{model_tag}_{sys_hash:016x}")
            };
            let cache_path =
                prefix_cache::resolve_cache_dir().join(format!("prefix_{prefix_key}.bin"));
            if !disable_prefix_cache && bundle.cached_prefix.is_empty() {
                if let Ok(Some(cached)) = prefix_cache::try_load_prefix_cache(
                    &cache_path,
                    &prompt_tokens,
                    &mut bundle.engine,
                ) {
                    bundle.cached_prefix = cached;
                }
            }

            let sys_prefix_tokens: Option<Vec<u32>> =
                if !disable_prefix_cache && bundle.cached_prefix.is_empty() {
                    sys_text.and_then(|text| {
                        bundle
                            .tokenizer
                            .encode(text.as_str(), false)
                            .ok()
                            .map(|enc| enc.get_ids().to_vec())
                    })
                } else {
                    None
                };

            let sys_prefix_len = sys_prefix_tokens.as_ref().map(|p| p.len());

            // If we have an invariant prefix that matches and is not yet cached on disk,
            // prefill it first and save to disk
            if let Some(ref pfx) = sys_prefix_tokens {
                if prompt_tokens.starts_with(pfx) && bundle.cached_prefix.is_empty() {
                    let pfx_len = pfx.len();
                    if let Ok(()) = bundle
                        .engine
                        .forward_stream(&prompt_tokens[..pfx_len], 0)
                        .map(|_| ())
                    {
                        let _ = prefix_cache::save_prefix_cache(&cache_path, pfx, &bundle.engine);
                        bundle.cached_prefix = pfx.clone();
                    }
                }
            }

            let mut common_len = if disable_prefix_cache {
                0
            } else {
                bundle
                    .cached_prefix
                    .iter()
                    .zip(&prompt_tokens)
                    .take_while(|(a, b)| a == b)
                    .count()
            };

            // If prompt is identical to what was cached, recompute at least the last token
            // so engine.scratch.x_norm is refreshed for next_token_with_history.
            if common_len > 0 && common_len == prompt_tokens.len() {
                common_len -= 1;
            }

            if common_len < bundle.cached_prefix.len() {
                bundle.engine.truncate_cache(common_len);
                bundle.cached_prefix.truncate(common_len);
            }

            if common_len < prompt_tokens.len() {
                let suffix = &prompt_tokens[common_len..];
                if let Err(e) = bundle.engine.forward_stream(suffix, common_len) {
                    let _ = tx.blocking_send(format!("AST-Micro prefill error: {e}"));
                    bundle.cached_prefix.clear();
                    bundle.engine.reset_cache();
                    bundle.engine.park();
                    return;
                }
                bundle.cached_prefix = prompt_tokens.clone();
            }
            let prefill_seconds = prefill_started.elapsed().as_secs_f64();
            let decode_started = std::time::Instant::now();
            let mut stats = NativeGenerationStats::default();

            let stop_tokens: Vec<u32> = [
                bundle.engine.eos_token_id(),
                bundle.tokenizer.token_to_id("<|im_end|>"),
                bundle.tokenizer.token_to_id("<|endoftext|>"),
                bundle.tokenizer.token_to_id("<|im_start|>"),
            ]
            .into_iter()
            .flatten()
            .collect();
            let is_eos = |tok: u32| stop_tokens.contains(&tok);

            let next_token =
                match bundle
                    .engine
                    .next_token_with_history(None, &sampling_history, false)
                {
                    Ok(t) => t,
                    Err(e) => {
                        let _ = tx.blocking_send(format!("AST-Micro sampling error: {e}"));
                        bundle.cached_prefix.clear();
                        bundle.engine.reset_cache();
                        bundle.engine.park();
                        return;
                    }
                };

            if is_eos(next_token) {
                let persistent_prefix_len = sys_prefix_len.unwrap_or(bundle.cached_prefix.len());
                bundle.engine.truncate_cache(persistent_prefix_len);
                bundle.cached_prefix.truncate(persistent_prefix_len);
                if bundle.engine.resident_layers < bundle.engine.block_count {
                    bundle.engine.evict_all();
                }
                bundle.engine.park();
                return;
            }

            let mut tos = TokenOutputStream::new(bundle.tokenizer.clone());
            let mut phrase_buffer = PhraseBuffer::new();
            let mut emitted = String::new();

            if let Ok(Some(chunk)) = tos.next_token(next_token) {
                if !push_safe_chunk(&chunk, &mut emitted, &mut phrase_buffer, &tx) {
                    phrase_buffer.flush(&tx);
                    let persistent_prefix_len =
                        sys_prefix_len.unwrap_or(bundle.cached_prefix.len());
                    bundle.engine.truncate_cache(persistent_prefix_len);
                    bundle.cached_prefix.truncate(persistent_prefix_len);
                    if bundle.engine.resident_layers < bundle.engine.block_count {
                        bundle.engine.evict_all();
                    }
                    bundle.engine.park();
                    return;
                }
            }

            // Generation loop using V4 Zero-Weight Lookahead (ZW-Spec) with Asymmetric Zero-Penalty Verification
            let mut zw_cache = ZwCache::new_for_model(is_blue);
            zw_cache.seed_prompt(&prompt_tokens);
            if let Some(&last_prompt) = prompt_tokens.last() {
                let p2 = if prompt_tokens.len() >= 2 {
                    Some(prompt_tokens[prompt_tokens.len() - 2])
                } else {
                    None
                };
                zw_cache.observe(p2, last_prompt, next_token);
            }

            let mut gen_tokens = vec![next_token];
            decoding::push_history_window(&mut sampling_history, next_token, policy.history_window);
            // The prefill already produces the first output token. Do not
            // forward beyond the final position when generation reaches the
            // model's context boundary.
            let max_gen = max_tokens
                .max(1)
                .min(bundle.engine.context_length() - prompt_tokens.len() + 1);
            let mut current_confirmed = next_token;
            let mut stream_pos = prompt_tokens.len();
            let mut draft_schedule = speculation::Schedule::new(speculation_mode);

            while gen_tokens.len() < max_gen {
                if tx.is_closed() {
                    break;
                }

                let remaining = max_gen.saturating_sub(gen_tokens.len());
                let prev2 = if gen_tokens.len() >= 2 {
                    Some(gen_tokens[gen_tokens.len() - 2])
                } else {
                    None
                };

                // Predict draft candidates: strictly high-confidence context and subword drafter
                let (d1_opt, d2_opt) = if !draft_schedule.should_draft() {
                    (None, None)
                } else if remaining >= 3 {
                    zw_cache.predict_pair(prev2, current_confirmed, &gen_tokens)
                } else if remaining >= 2 {
                    (
                        zw_cache.predict(prev2, current_confirmed, &gen_tokens),
                        None,
                    )
                } else {
                    (None, None)
                };

                // Static draft tables may come from a different tokenizer. Never
                // feed a guess outside this model's embedding vocabulary.
                let valid_draft = |d: &u32| {
                    valid_draft_token(*d, &stop_tokens, |t| bundle.engine.accepts_input_token(t))
                };
                let d1_valid = d1_opt.filter(valid_draft);
                let d2_valid = d2_opt.filter(valid_draft);

                if let (Some(d1), Some(d2)) = (d1_valid, d2_valid) {
                    stats.trio_steps += 1;
                    stats.proposed_drafts += 2;
                    // V5 Architecture: 3-Token Speculative Step (reads weights ONCE for 3 tokens)
                    match bundle.engine.speculative_trio_step(
                        current_confirmed,
                        d1,
                        d2,
                        stream_pos,
                        &sampling_history,
                        &stop_tokens,
                    ) {
                        Ok(outcome) => {
                            stats.matched_drafts += outcome.matched_count;
                            draft_schedule.observe(outcome.matched_count);

                            let mut stopped = false;
                            for &tok in &outcome.accepted_tokens {
                                if !is_eos(tok) {
                                    let prev_p2 = if gen_tokens.len() >= 2 {
                                        Some(gen_tokens[gen_tokens.len() - 2])
                                    } else {
                                        None
                                    };
                                    if let Some(&last_tok) = gen_tokens.last() {
                                        zw_cache.observe(prev_p2, last_tok, tok);
                                    }
                                    gen_tokens.push(tok);
                                    if is_repetition_loop(&gen_tokens) {
                                        stopped = true;
                                        break;
                                    }
                                    decoding::push_history_window(
                                        &mut sampling_history,
                                        tok,
                                        policy.history_window,
                                    );

                                    if let Ok(Some(chunk)) = tos.next_token(tok) {
                                        if !push_safe_chunk(
                                            &chunk,
                                            &mut emitted,
                                            &mut phrase_buffer,
                                            &tx,
                                        ) {
                                            stopped = true;
                                            break;
                                        }
                                    }
                                    if gen_tokens.len() >= max_gen {
                                        stopped = true;
                                        break;
                                    }
                                } else {
                                    stopped = true;
                                    break;
                                }
                            }

                            current_confirmed = outcome.last_confirmed;
                            stream_pos = outcome.stream_pos;

                            if stopped || outcome.is_eos {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = tx.blocking_send(format!("AST-Micro speculative error: {e}"));
                            break;
                        }
                    }
                } else if let Some(draft_tok) = d1_valid {
                    stats.pair_steps += 1;
                    stats.proposed_drafts += 1;
                    // V5 Architecture: 2-Token Speculative Step fallback
                    let predict_next_medusa = false;
                    match bundle.engine.speculative_pair_step(
                        current_confirmed,
                        draft_tok,
                        stream_pos,
                        &sampling_history,
                        &stop_tokens,
                        predict_next_medusa,
                    ) {
                        Ok(outcome) => {
                            stats.matched_drafts += usize::from(outcome.draft_matched);
                            draft_schedule.observe(usize::from(outcome.draft_matched));

                            let mut stopped = false;
                            for &tok in &outcome.accepted_tokens {
                                if !is_eos(tok) {
                                    let prev_p2 = if gen_tokens.len() >= 2 {
                                        Some(gen_tokens[gen_tokens.len() - 2])
                                    } else {
                                        None
                                    };
                                    if let Some(&last_tok) = gen_tokens.last() {
                                        zw_cache.observe(prev_p2, last_tok, tok);
                                    }
                                    gen_tokens.push(tok);
                                    if is_repetition_loop(&gen_tokens) {
                                        stopped = true;
                                        break;
                                    }
                                    decoding::push_history_window(
                                        &mut sampling_history,
                                        tok,
                                        policy.history_window,
                                    );

                                    if let Ok(Some(chunk)) = tos.next_token(tok) {
                                        if !push_safe_chunk(
                                            &chunk,
                                            &mut emitted,
                                            &mut phrase_buffer,
                                            &tx,
                                        ) {
                                            stopped = true;
                                            break;
                                        }
                                    }
                                    if gen_tokens.len() >= max_gen {
                                        stopped = true;
                                        break;
                                    }
                                } else {
                                    stopped = true;
                                    break;
                                }
                            }

                            current_confirmed = outcome.last_confirmed;
                            stream_pos = outcome.stream_pos;

                            if stopped || outcome.is_eos {
                                break;
                            }
                        }
                        Err(e) => {
                            let _ = tx.blocking_send(format!("AST-Micro speculative error: {e}"));
                            break;
                        }
                    }
                } else {
                    stats.autoregressive_steps += 1;
                    // Pure Autoregressive 1-token step
                    if let Err(e) = bundle
                        .engine
                        .forward_stream(&[current_confirmed], stream_pos)
                    {
                        let _ = tx.blocking_send(format!("AST-Micro forward error: {e}"));
                        break;
                    }
                    stream_pos += 1;

                    let next_tok =
                        match bundle
                            .engine
                            .next_token_with_history(None, &sampling_history, false)
                        {
                            Ok(t) => t,
                            Err(e) => {
                                let _ = tx.blocking_send(format!("AST-Micro sampling error: {e}"));
                                break;
                            }
                        };

                    if is_eos(next_tok) {
                        break;
                    }

                    let prev_p2 = if gen_tokens.len() >= 2 {
                        Some(gen_tokens[gen_tokens.len() - 2])
                    } else {
                        None
                    };
                    zw_cache.observe(prev_p2, current_confirmed, next_tok);

                    gen_tokens.push(next_tok);
                    if is_repetition_loop(&gen_tokens) {
                        break;
                    }
                    decoding::push_history_window(
                        &mut sampling_history,
                        next_tok,
                        policy.history_window,
                    );
                    current_confirmed = next_tok;

                    if let Ok(Some(chunk)) = tos.next_token(next_tok) {
                        if !push_safe_chunk(&chunk, &mut emitted, &mut phrase_buffer, &tx) {
                            break;
                        }
                    }

                    if gen_tokens.len() >= max_gen {
                        break;
                    }
                }
            }

            if let Ok(Some(rest)) = tos.decode_rest() {
                let _ = push_safe_chunk(&rest, &mut emitted, &mut phrase_buffer, &tx);
            }

            phrase_buffer.flush(&tx);

            if report_stats {
                let decode_seconds = decode_started.elapsed().as_secs_f64();
                eprintln!(
                    "NIOXS_INFERENCE_STATS {}",
                    serde_json::json!({
                        "backend": "native_cpu", "model": stats_model,
                        "speculation_mode": speculation_mode.name(),
                        "prompt_tokens": prompt_tokens.len(), "generated_tokens": gen_tokens.len(),
                        "prefill_seconds": prefill_seconds, "decode_seconds": decode_seconds,
                        "decode_tokens_per_second": gen_tokens.len() as f64 / decode_seconds,
                        "steps": stats, "generated_token_ids": gen_tokens,
                    })
                );
            }

            let persistent_prefix_len = sys_prefix_len.unwrap_or(bundle.cached_prefix.len());
            bundle.engine.truncate_cache(persistent_prefix_len);
            bundle.cached_prefix.truncate(persistent_prefix_len);
            if bundle.engine.resident_layers < bundle.engine.block_count {
                bundle.engine.evict_all();
            }
            bundle.engine.park();
            #[cfg(target_os = "linux")]
            unsafe {
                libc::malloc_trim(0);
            }
        });

        Ok(rx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::models::wordlevel::WordLevel;

    #[test]
    fn companion_prompts_prioritize_relevance_and_uncertainty() {
        let blue = blue_system();
        assert!(blue.contains("Answer the user's actual question directly"));
        assert!(blue.contains("never invent API names"));
        assert!(!blue.contains("staff engineer"));

        let beluga = beluga_system();
        assert!(beluga.contains("exactly one brief, relevant <think>...</think> block"));
        assert!(beluga.contains("never invent API names"));
    }

    #[test]
    fn blue_engine_prompt_uses_the_shared_blue_policy() {
        let engine = AstEngine::from_paths(
            PathBuf::from("blue.vmicrolm-reflex.gguf"),
            PathBuf::from("blue-tokenizer.json"),
        );
        let prompt = engine
            .format_prompt_for_engine("answer briefly")
            .expect("Blue prompt should format");
        assert!(prompt.contains(blue_system()));
        assert!(prompt.contains("answer briefly"));
    }

    #[test]
    fn tiger_engine_prompt_uses_the_shared_tiger_policy() {
        let engine = AstEngine::from_paths(
            PathBuf::from("tiger.3b-q4km.gguf"),
            PathBuf::from("tiger-tokenizer.json"),
        );
        let prompt = engine
            .format_prompt_for_engine("implement lock-free ring buffer")
            .expect("Tiger prompt should format");
        assert!(prompt.contains(tiger_system()));
        assert!(prompt.contains("NOT a companion"));
        assert!(prompt.contains("implement lock-free ring buffer"));
    }

    #[test]
    fn rabbit_engine_prompt_uses_the_shared_rabbit_policy() {
        let engine = AstEngine::from_paths(
            PathBuf::from("rabbit.3b-q4km.gguf"),
            PathBuf::from("rabbit-tokenizer.json"),
        );
        let prompt = engine
            .format_prompt_for_engine("diagnose memory leak in tokio broadcast channel")
            .expect("Rabbit prompt should format");
        assert!(prompt.contains(rabbit_system()));
        assert!(prompt.contains("<think>"));
        assert!(prompt.contains("diagnose memory leak in tokio broadcast channel"));
    }

    #[test]
    fn generation_budget_stops_at_the_last_predictable_context_position() {
        assert_eq!(output_budget(8160, 8192, 4096).unwrap(), 33);
        assert_eq!(output_budget(8192, 8192, 4096).unwrap(), 1);
        assert_eq!(output_budget(10, 8192, 5).unwrap(), 5);
        assert!(output_budget(8193, 8192, 1).is_err());
        assert!(output_budget(0, 8192, 1).is_err());
    }

    fn filtered_stream(text: &str) -> String {
        let text = text.to_owned();
        let (tx, mut rx) = mpsc::channel(512);
        std::thread::spawn(move || {
            let mut emitted = String::new();
            let mut buffer = PhraseBuffer::new();
            for c in text.chars() {
                if !push_safe_chunk(&c.to_string(), &mut emitted, &mut buffer, &tx) {
                    break;
                }
            }
            buffer.flush(&tx);
        })
        .join()
        .unwrap();
        let mut result = String::new();
        while let Some(chunk) = rx.blocking_recv() {
            result.push_str(&chunk);
        }
        result
    }

    #[test]
    fn streaming_preserves_plan_tags_and_ordinary_text() {
        let plan = "<manta_plan><step id=\"deploy-staging\" depends_on=\"\"><name>Deploy to staging</name><description>Verify backend dependencies and answer requests — café.</description><command>deploy --target staging</command><rollback>restore previous backend</rollback></step><endpoint>ready</endpoint><tagline>Ready</tagline></manta_plan>";
        assert_eq!(stop_position(plan), None);
        assert_eq!(filtered_stream(plan), plan);
    }

    #[test]
    fn streaming_still_stops_control_tokens_and_reserved_tags() {
        for marker in [
            "<|im_end|>",
            "<|im_start|>user",
            "<endoftext>",
            "</thought>",
            "<invariant>",
            "<thought_tag>",
            "<answer extra=\"an attribute longer than the stop phrase window\">",
        ] {
            assert_eq!(
                filtered_stream(&format!("Safe text. {marker}hidden")),
                "Safe text. "
            );
        }
    }

    #[test]
    fn streaming_preserves_inequalities_and_code_comparisons() {
        let code = "fn fibonacci(n: u32) -> u64 {\n    if n <= 1 {\n        return n as u64;\n    }\n    let mut a = 0;\n}";
        assert_eq!(filtered_stream(code), code);
    }

    #[test]
    fn speculative_drafts_must_fit_the_model_vocabulary() {
        let in_skate_vocab = |token| token < 49_152;
        assert!(valid_draft_token(49_151, &[2], in_skate_vocab));
        assert!(!valid_draft_token(56_928, &[2], in_skate_vocab));
        assert!(!valid_draft_token(2, &[2], in_skate_vocab));
        assert!(!valid_draft_token(0, &[2], in_skate_vocab));
    }

    #[test]
    fn test_phrase_buffer_groups_words_before_flushing() {
        let (tx, mut rx) = mpsc::channel(10);
        std::thread::spawn(move || {
            let mut pb = PhraseBuffer::new();

            assert!(pb.push("Hello", &tx));
            assert!(pb.push(" world", &tx));
            assert!(pb.push(" from", &tx));
            assert!(pb.push(" NioXS", &tx));
            assert!(pb.push(" tail", &tx));
            pb.flush(&tx);
        })
        .join()
        .unwrap();

        let chunk1 = rx
            .blocking_recv()
            .expect("Should flush first token immediately");
        assert_eq!(chunk1, "Hello");

        let chunk2 = rx
            .blocking_recv()
            .expect("Should flush second token immediately");
        assert_eq!(chunk2, " world");
    }

    #[test]
    fn test_prompt_lookup_finds_ngram() {
        let tokens = vec![10, 20, 30, 40, 50, 10, 20];
        let cand = AstEngine::find_candidate_ngram(&tokens, 2);
        assert_eq!(cand, Some(30));
    }

    #[test]
    fn test_zw_cache_predicts_bigrams_and_trigrams() {
        let mut cache = ZwCache::new();
        // Seed a sequence: A -> B -> C -> D, then A -> B -> C
        cache.observe(None, 1, 2);
        cache.observe(Some(1), 2, 3);
        cache.observe(Some(2), 3, 4);

        cache.observe(None, 1, 2);
        cache.observe(Some(1), 2, 3);

        // Bigram 1 -> 2 observed twice
        assert_eq!(cache.predict(None, 1, &[]), Some(2));
        // Trigram (1, 2) -> 3 observed twice
        assert_eq!(cache.predict(Some(1), 2, &[]), Some(3));
        // Single observation trigram (2, 3) -> 4 with 100% confidence
        assert_eq!(cache.predict(Some(2), 3, &[]), Some(4));
        // Unknown token has no prediction
        assert_eq!(cache.predict(None, 999, &[]), None);
    }

    fn tokenizer() -> Tokenizer {
        let model = WordLevel::builder()
            .vocab(
                [(String::from("hello"), 0), (String::from("<|im_end|>"), 1)]
                    .into_iter()
                    .collect(),
            )
            .unk_token(String::from("hello"))
            .build()
            .unwrap();
        Tokenizer::new(model)
    }

    #[test]
    fn matching_tokenizer_accepts_unused_gguf_padding() {
        let tokens = [
            String::from("hello"),
            String::from("<|im_end|>"),
            String::from("[PAD2]"),
        ];
        AstEngine::validate_tokenizer(&tokenizer(), &tokens).unwrap();
    }

    #[test]
    fn rejects_remapped_special_tokens_and_out_of_range_ids() {
        let tokens = [String::from("<|im_end|>"), String::from("hello")];
        assert!(AstEngine::validate_tokenizer(&tokenizer(), &tokens).is_err());
        let tokens = [String::from("hello")];
        assert!(AstEngine::validate_tokenizer(&tokenizer(), &tokens).is_err());
    }

    #[test]
    fn rejects_missing_model_tokens() {
        let tokens = [
            String::from("hello"),
            String::from("<|im_end|>"),
            String::from("world"),
        ];
        assert!(AstEngine::validate_tokenizer(&tokenizer(), &tokens).is_err());
    }

    #[test]
    fn variant_tokenizers_stay_beside_the_model() {
        assert_eq!(
            AstEngine::tokenizer_for_model(std::path::Path::new("/cache/nio-ray-dev.Q4_K_M.gguf")),
            PathBuf::from("/cache/nio-ray-dev-tokenizer.json")
        );
        assert_eq!(
            AstEngine::tokenizer_for_model(std::path::Path::new("/cache/nio-ray.Q4_K_M.gguf")),
            PathBuf::from("/cache/tokenizer.json")
        );
    }

    #[test]
    fn test_ray_generation_speed() {
        let handle = std::thread::Builder::new()
            .name("test_ray_generation_speed".to_string())
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                let rt = tokio::runtime::Builder::new_multi_thread()
                    .enable_all()
                    .thread_stack_size(8 * 1024 * 1024)
                    .build()
                    .unwrap();
                rt.block_on(async {
                    if let Ok(engine) = AstEngine::new() {
                        if engine.ensure_loaded().await.is_ok() {
                            let mut guard = engine.bundle.lock().await;
                            if let Some(bundle) = guard.as_mut() {
                                let prompt_tokens = vec![1, 2, 3, 4, 5];
                                bundle.engine.reset_cache();
                                bundle.engine.evict_all();
                                let hidden =
                                    bundle.engine.forward_stream(&prompt_tokens, 0).unwrap();
                                let tok = bundle.engine.next_token(&hidden, None).unwrap();
                                assert!(tok > 0);
                                let (rss, _hwm) = memory_mb();
                                assert!(
                                    rss < 350.0,
                                    "Resident RAM was {rss}MB, expected <350MB (0.5B backbone)"
                                );
                            }
                        }
                    }
                });
            })
            .unwrap();
        handle.join().unwrap();
    }
}
