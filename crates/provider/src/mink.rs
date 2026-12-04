//! # Nio Mink (`vMicroLM-Growth`)
//!
//! Self-healing, self-growing hybrid conversational + coding assistant:
//! - `0.5B` Scout (`mink-scout-0.5b-q4_k_m.gguf`) for fast chat, memory recall & first pass
//! - `1.5B` Builder (`mink-builder-1.5b-q4_k_m.gguf`) for dual-mode direct + bounded `<think>` healing & 4-tool loop
//! - SimSimi-inspired instant `/teach` & healed memory (`~/.nioxs/mink_memory.jsonl`)
//! - Verified replay buffer (`~/.nioxs/mink_replay.jsonl`) for sleep-cycle LoRA growth

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MinkMemory {
    pub id: u64,
    pub scope: String,
    pub trigger: String,
    pub content: String,
    pub source: String,
    pub verified: bool,
    pub created_at: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MinkReplayEntry {
    pub prompt: String,
    pub failed_draft: Option<String>,
    pub verifier_error: Option<String>,
    pub verified_solution: String,
    pub used_web: bool,
    pub created_at: u64,
}

pub fn nioxs_home_dir() -> PathBuf {
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_else(|_| ".".into());
    PathBuf::from(home).join(".nioxs")
}

pub fn memory_path() -> PathBuf {
    nioxs_home_dir().join("mink_memory.jsonl")
}

pub fn replay_path() -> PathBuf {
    nioxs_home_dir().join("mink_replay.jsonl")
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn tokenize(text: &str) -> HashSet<String> {
    text.to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|s| s.len() >= 2)
        .map(|s| s.to_string())
        .collect()
}

pub fn load_memories(path: &Path) -> Vec<MinkMemory> {
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<MinkMemory>(l).ok())
        .collect()
}

pub fn append_memory(
    path: &Path,
    scope: &str,
    trigger: &str,
    content: &str,
    source: &str,
    verified: bool,
) -> Result<MinkMemory, String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Failed to create memory dir: {e}"))?;
    }
    let existing = load_memories(path);
    let next_id = existing.iter().map(|m| m.id).max().unwrap_or(0) + 1;
    let entry = MinkMemory {
        id: next_id,
        scope: scope.to_string(),
        trigger: trigger.trim().to_string(),
        content: content.trim().to_string(),
        source: source.to_string(),
        verified,
        created_at: unix_now(),
    };
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("Failed to open memory file: {e}"))?;
    let line = serde_json::to_string(&entry).map_err(|e| format!("Serialize error: {e}"))?;
    writeln!(f, "{line}").map_err(|e| format!("Write error: {e}"))?;
    Ok(entry)
}

pub fn append_replay(path: &Path, entry: &MinkReplayEntry) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Failed to create replay dir: {e}"))?;
    }
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("Failed to open replay file: {e}"))?;
    let line = serde_json::to_string(entry).map_err(|e| format!("Serialize error: {e}"))?;
    writeln!(f, "{line}").map_err(|e| format!("Write error: {e}"))?;
    Ok(())
}

const WEB_MEMORY_TTL_SECS: u64 = 24 * 60 * 60;

fn is_memory_fresh(m: &MinkMemory, now: u64) -> bool {
    if m.source == "web_healed" {
        now.saturating_sub(m.created_at) <= WEB_MEMORY_TTL_SECS
    } else {
        true
    }
}

pub fn retrieve_memories(path: &Path, query: &str, limit: usize) -> Vec<MinkMemory> {
    let q_tokens = tokenize(query);
    if q_tokens.is_empty() {
        return Vec::new();
    }
    let now = unix_now();
    let mut scored: Vec<(usize, MinkMemory)> = load_memories(path)
        .into_iter()
        .filter(|m| is_memory_fresh(m, now))
        .filter_map(|m| {
            let mut m_tokens = tokenize(&m.trigger);
            m_tokens.extend(tokenize(&m.content));
            let overlap = q_tokens.intersection(&m_tokens).count();
            if overlap > 0 {
                let bonus = if m.verified { 1 } else { 0 };
                Some((overlap * 2 + bonus, m))
            } else {
                None
            }
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.id.cmp(&a.1.id)));
    scored.into_iter().take(limit).map(|(_, m)| m).collect()
}

pub fn forget_memories(path: &Path, target: &str) -> Result<usize, String> {
    if target.eq_ignore_ascii_case("all") {
        let count = load_memories(path).len();
        if path.exists() {
            fs::remove_file(path).map_err(|e| format!("Failed to remove memory file: {e}"))?;
        }
        return Ok(count);
    }
    let id: u64 = target
        .parse()
        .map_err(|_| format!("Invalid memory id '{target}' (use a number or 'all')"))?;
    let all = load_memories(path);
    let before = all.len();
    let kept: Vec<MinkMemory> = all.into_iter().filter(|m| m.id != id).collect();
    let removed = before.saturating_sub(kept.len());
    let mut out = String::new();
    for m in kept {
        if let Ok(line) = serde_json::to_string(&m) {
            out.push_str(&line);
            out.push('\n');
        }
    }
    fs::write(path, out).map_err(|e| format!("Failed to update memory file: {e}"))?;
    Ok(removed)
}

pub fn extract_natural_teaching(prompt: &str) -> Option<(String, String)> {
    let trimmed = prompt.trim();
    let lower = trimmed.to_ascii_lowercase();
    let prefixes = [
        "remember that ",
        "remember: ",
        "remember ",
        "from now on, ",
        "from now on ",
        "note that ",
        "note: ",
        "keep in mind that ",
        "keep in mind ",
        "learn that ",
        "learn: ",
        "correction: ",
        "actually, ",
        "no, ",
    ];
    for p in prefixes {
        if lower.starts_with(p) {
            let fact = trimmed[p.len()..].trim();
            if fact.len() >= 6 {
                let trigger = fact
                    .split(" is ")
                    .next()
                    .or_else(|| fact.split(" are ").next())
                    .unwrap_or(fact)
                    .trim();
                return Some((trigger.to_string(), fact.to_string()));
            }
        }
    }
    None
}

pub fn looks_like_code_prompt(prompt: &str) -> bool {
    if looks_like_python_code(prompt)
        || prompt.contains("```")
        || prompt.contains("fn ")
        || prompt.contains("func ")
    {
        return true;
    }
    let low = prompt.to_ascii_lowercase();
    [
        "write a function",
        "write an async",
        "write a python",
        "write a rust",
        "write a script",
        "write a program",
        "write a class",
        "implement ",
        "complete the following",
        "code block",
    ]
    .iter()
    .any(|kw| low.contains(kw))
}

pub fn looks_like_code_task(prompt: &str, response: &str) -> bool {
    response.contains("```")
        || response.contains("def ")
        || response.contains("fn ")
        || (response.is_empty() && looks_like_code_prompt(prompt))
}

/// Extracts Python code body from a model response (handling `<think>`, ```` ```python ````, ```` ```py ````, or bare ```` ``` ````).
pub fn extract_python_code_body(resp: &str) -> &str {
    let after_think = resp
        .rsplit_once("</think>")
        .map(|(_, r)| r)
        .unwrap_or(resp)
        .trim();
    if let Some(fence_idx) = after_think.find("```") {
        let after_open = &after_think[fence_idx + 3..];
        let body_start = after_open.find('\n').map(|i| i + 1).unwrap_or(0);
        let body = &after_open[body_start..];
        if let Some(close_idx) = body.find("```") {
            return body[..close_idx].trim();
        }
        return body.trim();
    }
    after_think
}

pub fn looks_like_knowledge_gap(resp: &str) -> bool {
    let lower = resp.to_ascii_lowercase();
    [
        "[search]",
        "[need_web]",
        "as an ai",
        "as of my last update",
        "knowledge cutoff",
        "don't have access",
        "cannot access",
        "do not have access",
        "i don't have a specific",
        "real-time access",
        "real-time information",
        "real-time updates",
        "no real-time",
        "i'm not sure",
        "i am not sure",
        "cannot verify",
        "check the official",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

fn strip_html_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for c in s.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    out.replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#x27;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

pub async fn fetch_web_grounding(query: &str) -> Option<String> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(8))
        .user_agent("Mozilla/5.0 (X11; Linux x86_64) NioXS-Mink/0.6")
        .build()
        .ok()?;
    let mut snippets = Vec::new();
    if let Ok(resp) = client
        .get("https://api.duckduckgo.com/")
        .query(&[
            ("q", query),
            ("format", "json"),
            ("no_html", "1"),
            ("skip_disambig", "1"),
        ])
        .send()
        .await
    {
        if let Ok(val) = resp.json::<serde_json::Value>().await {
            if let Some(abs) = val.get("AbstractText").and_then(|v| v.as_str()) {
                if !abs.trim().is_empty() {
                    snippets.push(abs.trim().to_string());
                }
            }
            if let Some(topics) = val.get("RelatedTopics").and_then(|v| v.as_array()) {
                for t in topics.iter().take(3) {
                    if let Some(txt) = t.get("Text").and_then(|v| v.as_str()) {
                        if !txt.trim().is_empty() {
                            snippets.push(txt.trim().to_string());
                        }
                    }
                }
            }
        }
    }

    if snippets.is_empty() {
        if let Ok(resp) = client
            .get("https://html.duckduckgo.com/html/")
            .query(&[("q", query)])
            .send()
            .await
        {
            if let Ok(html) = resp.text().await {
                for part in html.split("class=\"result__snippet\"").skip(1).take(4) {
                    if let Some((_, after_gt)) = part.split_once('>') {
                        if let Some((raw_snip, _)) = after_gt.split_once("</a>") {
                            let clean = strip_html_tags(raw_snip);
                            if !clean.is_empty() {
                                snippets.push(clean);
                            }
                        }
                    }
                }
            }
        }
    }

    if snippets.is_empty() {
        None
    } else {
        Some(snippets.join("\n- "))
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out: String = s.chars().take(max_chars).collect();
    if s.chars().count() > max_chars {
        out.push_str("\n...[truncated]");
    }
    out
}

/// Parses the first flat `<tool name="...">arg</tool>` tag emitted by the 1.5B Builder.
pub fn extract_tool_call(text: &str) -> Option<(String, String)> {
    let start = text.find("<tool ")?;
    let after_tag = &text[start + 6..];
    let gt = after_tag.find('>')?;
    let attr = &after_tag[..gt];
    let name = if let Some(rest) = attr.split("name=\"").nth(1) {
        rest.split('"').next()?.trim()
    } else if let Some(rest) = attr.split("name='").nth(1) {
        rest.split('\'').next()?.trim()
    } else {
        return None;
    };
    if name.is_empty() {
        return None;
    }
    let body_start = start + 6 + gt + 1;
    let body_rest = &text[body_start..];
    let end = body_rest.find("</tool>")?;
    let arg = body_rest[..end].trim().to_string();
    Some((name.to_string(), arg))
}

async fn fetch_web_page(url: &str) -> String {
    let trimmed = url.trim();
    if !trimmed.starts_with("http://") && !trimmed.starts_with("https://") {
        return "Error: web_fetch requires an http:// or https:// URL.".to_string();
    }
    let Ok(client) = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(8))
        .user_agent("Mozilla/5.0 (X11; Linux x86_64) NioXS-Mink/0.6")
        .build()
    else {
        return "Error: failed to build HTTP client.".to_string();
    };
    match client.get(trimmed).send().await {
        Ok(resp) => match resp.text().await {
            Ok(html) => {
                let clean = strip_html_tags(&html);
                if clean.is_empty() {
                    "Page returned empty text.".to_string()
                } else {
                    truncate_chars(&clean, 2500)
                }
            }
            Err(e) => format!("Error reading response body: {e}"),
        },
        Err(e) => format!("Error fetching URL: {e}"),
    }
}

fn read_local_file(path_str: &str) -> String {
    let trimmed = path_str.trim();
    if trimmed.is_empty() {
        return "Error: empty file path.".to_string();
    }
    let path = Path::new(trimmed);
    match fs::read_to_string(path) {
        Ok(content) => truncate_chars(&content, 3000),
        Err(e) => format!("Error reading '{trimmed}': {e}"),
    }
}

async fn run_python_snippet(code: &str) -> String {
    let trimmed = code.trim();
    if trimmed.is_empty() {
        return "Error: empty python snippet.".to_string();
    }
    let script_path = std::env::temp_dir().join(format!(
        "nioxs_mink_tool_{}_{}.py",
        std::process::id(),
        unix_now()
    ));
    if let Err(e) = fs::write(&script_path, trimmed) {
        return format!("Error writing temp python script: {e}");
    }
    let mut cmd = tokio::process::Command::new("python3");
    cmd.arg(&script_path);
    let result = tokio::time::timeout(std::time::Duration::from_secs(5), cmd.output()).await;
    let _ = fs::remove_file(&script_path);
    match result {
        Ok(Ok(out)) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            let combined = match (stdout.trim().is_empty(), stderr.trim().is_empty()) {
                (false, true) => stdout.trim().to_string(),
                (true, false) => format!("stderr:\n{}", stderr.trim()),
                (false, false) => format!("{}\nstderr:\n{}", stdout.trim(), stderr.trim()),
                (true, true) => "(python3 exited 0 with no output)".to_string(),
            };
            truncate_chars(&combined, 1500)
        }
        Ok(Err(e)) => format!("Error running python3: {e}"),
        Err(_) => "Error: python3 execution timed out after 5s.".to_string(),
    }
}

/// Executes one of the 4 bounded Mink tools (`web_search`, `web_fetch`, `read_file`, `run_python`).
pub async fn execute_tool(name: &str, arg: &str) -> String {
    match name.trim() {
        "web_search" => fetch_web_grounding(arg.trim())
            .await
            .unwrap_or_else(|| "No web search results found.".to_string()),
        "web_fetch" => fetch_web_page(arg).await,
        "read_file" => read_local_file(arg),
        "run_python" => run_python_snippet(arg).await,
        other => format!(
            "Error: unsupported tool '{other}'. Allowed tools: web_search, web_fetch, read_file, run_python."
        ),
    }
}

/// Discovers installed Mink LoRA adapter directories for a given tier prefix.
pub fn list_wave1_domains(tier_prefix: &str) -> Vec<(String, PathBuf)> {
    let models_dir = nioxs_artifacts::resolve_models_dir();
    let base = nioxs_home_dir().join("loras");
    let mut found = Vec::new();
    let (prefixes, search_dirs): (Vec<String>, Vec<PathBuf>) = match tier_prefix {
        "tiny-builder-135m" => (
            vec![
                "tiny-builder-135m.".to_string(),
                "mink-xs-builder-135m.".to_string(),
            ],
            vec![
                models_dir.join("mink_xs_loras"),
                models_dir.join("wave1_loras"),
                base.join("wave1"),
                base,
            ],
        ),
        "mink-scout-0.5b" | "mink-s-reflex-0.5b" => (
            vec![
                "mink-s-reflex-0.5b.".to_string(),
                "mink-scout-0.5b.".to_string(),
            ],
            vec![
                models_dir.join("mink_s_loras"),
                models_dir.join("wave1_loras"),
                base.join("wave1"),
                base,
            ],
        ),
        _ => (
            vec![format!("{tier_prefix}.")],
            vec![
                models_dir.join("mink_loras"),
                models_dir.join("wave1_loras"),
                base.join("wave1"),
                base,
            ],
        ),
    };
    for dir in search_dirs {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_dir() || !p.join("adapter_config.json").is_file() {
                continue;
            }
            if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                if let Some(domain) = prefixes.iter().find_map(|pfx| name.strip_prefix(pfx)) {
                    if !found.iter().any(|(d, _): &(String, PathBuf)| d == domain) {
                        found.push((domain.to_string(), p));
                    }
                }
            }
        }
    }
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found
}

/// Picks the best Wave 1/2 LoRA path matching the Scout's domain verdict.
pub fn match_wave1_domain<'a>(
    domains: &'a [(String, PathBuf)],
    verdict: &str,
) -> Option<&'a (String, PathBuf)> {
    let low = verdict.trim().to_ascii_lowercase();
    let tokens: Vec<&str> = low
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
        .filter(|t| !t.is_empty())
        .collect();
    domains
        .iter()
        .find(|(d, _)| low.contains(d.as_str()))
        .or_else(|| {
            domains.iter().find(|(d, _)| {
                d.split('-')
                    .any(|part| tokens.contains(&part) || (part.len() >= 3 && low.contains(part)))
            })
        })
}

/// Returns true when the prompt clearly contains or requests Python code.
pub fn looks_like_python_code(prompt: &str) -> bool {
    let low = prompt.to_ascii_lowercase();
    low.contains("python")
        || prompt.contains("def ")
        || prompt.contains("from typing import")
        || (prompt.contains("assert ") && prompt.contains('('))
        || (prompt.contains("\"\"\"") && prompt.contains("->"))
}

/// Deterministic fallback domain matcher when the 135M router returns NONE or misses.
pub fn infer_mink_domain<'a>(
    domains: &'a [(String, PathBuf)],
    prompt: &str,
) -> Option<&'a (String, PathBuf)> {
    let p = prompt.to_ascii_lowercase();
    let rules: &[(&str, &[&str])] = &[
        // Wave 5 & 6 specific tool/framework cues first
        ("docker-containers", &["dockerfile", "docker compose", "docker-compose", "multi-stage"]),
        ("k8s-orchestration", &["kubernetes", "k8s", "kubectl", "helm"]),
        ("cicd-actions", &["github actions", "ci/cd", "workflow yaml"]),
        ("iac-terraform", &["terraform", "tfvars", "iac "]),
        ("observability", &["prometheus", "opentelemetry", "otel", "grafana"]),
        ("sec-audit", &["owasp", "sql injection", "sqli", "xss", "hardening"]),
        ("auth-crypto", &["jwt", "oauth2", "oauth", "rbac", "bcrypt", "argon2"]),
        ("frontend-react", &["react", "next.js", "nextjs", "usestate", "useeffect"]),
        ("ui-css-a11y", &["tailwind", "aria-label", "accessibility", "a11y", "focus ring"]),
        ("mobile-cross", &["flutter", "react native", "swiftui", "android"]),
        ("wasm-edge", &["webassembly", "wasm", "cloudflare worker"]),
        ("e2e-browser", &["playwright", "e2e test", "end-to-end"]),
        ("unit-testing", &["pytest", "cargo test", "jest", "unit test", "mock"]),
        ("perf-bench", &["benchmark", "load test", "latency budget", "profiling"]),
        ("cli-tooling", &["argparse", "clap", "cli script", "exit code", "tui"]),
        // Wave 3 & 4
        ("system-arch", &["microservices", "distributed system", "architecture"]),
        ("api-design", &["graphql", "grpc", "openapi", "rest api", "pagination"]),
        ("concurrency-async", &["goroutine", "asyncio", "mutex", "deadlock", "race condition"]),
        ("systems-lowlevel", &["simd", "syscall", "memory layout", "mmap"]),
        ("networking-http", &["reverse proxy", "websocket", "tcp", "udp", "tls", "dns"]),
        ("debugging-rca", &["stack trace", "root cause", "segfault", "bug triage"]),
        ("algo-complexity", &["big-o", "dynamic programming", "dijkstra", "time complexity"]),
        ("code-review", &["code review", "refactor"]),
        ("db-schema", &["normalization", "migration", "query plan", "foreign key"]),
        ("nosql-cache", &["redis", "mongodb", "dynamodb", "caching"]),
        ("data-json-etl", &["parquet", "etl", "jq ", "csv transform"]),
        ("ml-pytorch", &["pytorch", "torch.nn", "lora", "dataloader"]),
        ("llm-rag", &["rag", "embedding", "chunking", "vector store"]),
        ("data-viz", &["pandas", "polars", "matplotlib", "numpy"]),
        ("streaming-queue", &["kafka", "rabbitmq", "pub/sub"]),
        ("search-fts", &["bm25", "full-text search", "vector index"]),
        // Wave 1A, 1B & 2
        ("go-concurrency", &["golang", "go function", " in go", "go channel"]),
        ("sql-postgres", &["postgresql", "postgres", "sql query", "select ", "join "]),
        ("rust-cargo", &["rust", "cargo", "tokio", "borrow checker"]),
        ("python-async", &["python", "fastapi", "asyncio", "aiohttp", "pydantic"]),
        ("typescript-node", &["typescript", "node.js", "nodejs", "interface "]),
        ("cpp-c", &["c++", "cpp", "std::", "cmake"]),
        ("java-kotlin", &["java ", "kotlin", "spring boot"]),
        ("csharp-dotnet", &["c#", "csharp", ".net", "dotnet"]),
        ("bash-linux", &["bash", "shell script", "systemd", "chmod"]),
        ("swift-ios", &["swift", "xcode"]),
        ("php-laravel", &["php", "laravel"]),
        ("ruby-rails", &["ruby", "rails"]),
        ("dart-flutter", &["dart"]),
        ("scala-jvm", &["scala", "akka"]),
        ("r-stats", &["ggplot", "r language", "anova", "dataframe in r"]),
        ("lua-scripting", &["lua", "neovim"]),
        ("html-css", &["html", "css", "flexbox"]),
        ("haskell-fp", &["haskell", "monad", "ghci"]),
        ("elixir-otp", &["elixir", "genserver", "phoenix"]),
        ("perl-regex", &["perl"]),
        ("git-workflow", &["git ", "rebase", "squash", "cherry-pick", "bisect"]),
        ("regex-text", &["regex", "regular expression", "sed ", "awk "]),
        ("docs-summary", &["summarize", "readme", "changelog"]),
        ("math-logic", &["prove ", "discrete math", "algebra", "equation"]),
        ("writing-edit", &["grammar", "rewrite", "polite email"]),
        ("brainstorm-plan", &["pros and cons", "pros/cons", "checklist", "brainstorm"]),
        ("explain-concepts", &["explain ", "in simple terms", "what is "]),
    ];
    for (slug, cues) in rules {
        if cues.iter().any(|c| p.contains(c)) {
            if let Some(found) = domains.iter().find(|(d, _)| d == slug) {
                return Some(found);
            }
        }
    }
    None
}

const WAVE1A_DOMAINS: &[&str] = &[
    "rust-cargo",
    "python-async",
    "typescript-node",
    "cpp-c",
    "java-kotlin",
    "csharp-dotnet",
    "bash-linux",
    "swift-ios",
    "php-laravel",
];

const WAVE1B_DOMAINS: &[&str] = &[
    "go-concurrency",
    "sql-postgres",
    "ruby-rails",
    "dart-flutter",
    "scala-jvm",
    "r-stats",
    "lua-scripting",
    "html-css",
    "haskell-fp",
    "elixir-otp",
    "perl-regex",
];

const WAVE1_ALL_DOMAINS: &[&str] = &[
    "rust-cargo",
    "python-async",
    "typescript-node",
    "cpp-c",
    "java-kotlin",
    "csharp-dotnet",
    "bash-linux",
    "swift-ios",
    "php-laravel",
    "go-concurrency",
    "sql-postgres",
    "ruby-rails",
    "dart-flutter",
    "scala-jvm",
    "r-stats",
    "lua-scripting",
    "html-css",
    "haskell-fp",
    "elixir-otp",
    "perl-regex",
];

const WAVE2_DOMAINS: &[&str] = &[
    "general-qa",
    "math-logic",
    "writing-edit",
    "docs-summary",
    "explain-concepts",
    "brainstorm-plan",
    "regex-text",
    "git-workflow",
];

const WAVE3_DOMAINS: &[&str] = &[
    "system-arch",
    "api-design",
    "concurrency-async",
    "systems-lowlevel",
    "networking-http",
    "debugging-rca",
    "algo-complexity",
    "code-review",
];

const WAVE4_DOMAINS: &[&str] = &[
    "db-schema",
    "nosql-cache",
    "data-json-etl",
    "ml-pytorch",
    "llm-rag",
    "data-viz",
    "streaming-queue",
    "search-fts",
];

const WAVE5_DOMAINS: &[&str] = &[
    "docker-containers",
    "k8s-orchestration",
    "cicd-actions",
    "iac-terraform",
    "linux-sysadmin",
    "observability",
    "sec-audit",
    "auth-crypto",
];

const WAVE6_DOMAINS: &[&str] = &[
    "frontend-react",
    "ui-css-a11y",
    "mobile-cross",
    "wasm-edge",
    "unit-testing",
    "e2e-browser",
    "perf-bench",
    "cli-tooling",
];

/// Returns `(release_tag, dest_subdir, prefix, domains)` packs for a Mink tier.
pub fn mink_lora_packs(tier: &str) -> &'static [(&'static str, &'static str, &'static str, &'static [&'static str])] {
    match tier {
        "mink-xs" => &[
            ("v0.6.5", "mink_xs_loras", "tiny-builder-135m", WAVE1A_DOMAINS),
            ("v0.9.5", "mink_xs_loras", "tiny-builder-135m", WAVE1B_DOMAINS),
            ("v0.9.4", "mink_xs_loras", "mink-xs-builder-135m", WAVE2_DOMAINS),
            ("v0.9.6", "mink_xs_loras", "mink-xs-builder-135m", WAVE3_DOMAINS),
            ("v0.9.7", "mink_xs_loras", "mink-xs-builder-135m", WAVE4_DOMAINS),
            ("v0.9.8", "mink_xs_loras", "mink-xs-builder-135m", WAVE5_DOMAINS),
            ("v0.9.9", "mink_xs_loras", "mink-xs-builder-135m", WAVE6_DOMAINS),
        ],
        "mink" => &[
            ("v0.9.10", "mink_loras", "mink-builder-1.5b", WAVE1_ALL_DOMAINS),
            ("v0.9.11", "mink_loras", "mink-builder-1.5b", WAVE2_DOMAINS),
            ("v0.9.12", "mink_loras", "mink-builder-1.5b", WAVE3_DOMAINS),
            ("v0.9.13", "mink_loras", "mink-builder-1.5b", WAVE4_DOMAINS),
            ("v0.9.14", "mink_loras", "mink-builder-1.5b", WAVE5_DOMAINS),
            ("v0.9.15", "mink_loras", "mink-builder-1.5b", WAVE6_DOMAINS),
        ],
        _ => &[],
    }
}

fn invalidate_lora_prefix_cache(folder: &str) {
    let cache_dir = nioxs_home_dir().join("cache");
    if let Ok(entries) = fs::read_dir(&cache_dir) {
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str() {
                if name.starts_with("prefix_") && name.contains(folder) {
                    let _ = fs::remove_file(entry.path());
                }
            }
        }
    }
}

/// Pulls Wave 1-6 LoRA adapters for Mink tiers from GitHub Releases.
pub async fn pull_wave1_loras(tier: &str, force_update: bool) -> anyhow::Result<()> {
    pull_mink_loras_filtered(tier, None, force_update).await
}

/// Pulls either all Wave 1-6 LoRAs (`domain_filter = None`) or a single domain (`Some("python-async")`)
/// and pre-generates `adapter_model.gguf` natively in Rust.
pub async fn pull_mink_loras_filtered(
    tier: &str,
    domain_filter: Option<&str>,
    force_update: bool,
) -> anyhow::Result<()> {
    let packs = mink_lora_packs(tier);
    if packs.is_empty() {
        return Ok(());
    }

    let mut pending = Vec::new();
    for (release_tag, dest_subdir, prefix, names) in packs {
        let dest_dir = nioxs_artifacts::resolve_models_dir().join(dest_subdir);
        fs::create_dir_all(&dest_dir)?;
        for name in *names {
            if let Some(target_dom) = domain_filter {
                if *name != target_dom {
                    continue;
                }
            }
            let folder = format!("{prefix}.{name}");
            if !force_update && dest_dir.join(&folder).is_dir() {
                let _ = nioxs_engine::lora::ensure_gguf_adapter_file(&dest_dir.join(&folder));
                continue;
            }
            pending.push((*release_tag, dest_dir.clone(), folder));
        }
    }
    if let Some(target_dom) = domain_filter {
        if pending.is_empty() {
            anyhow::bail!("Unknown Mink LoRA domain '{target_dom}' for tier '{tier}'");
        }
    }
    if pending.is_empty() {
        return Ok(());
    }

    let client = reqwest::Client::new();
    let total = pending.len();
    for (idx, (release_tag, dest_dir, folder)) in pending.into_iter().enumerate() {
        let archive_name = format!("{folder}.tar.gz");
        let url = format!(
            "https://github.com/nio-labs/nio-xs-models/releases/download/{release_tag}/{archive_name}"
        );
        print!(
            "\r\x1b[2KPulling Mink LoRAs [{}/{}] {} ({})...",
            idx + 1,
            total,
            archive_name,
            release_tag
        );
        let _ = std::io::stdout().flush();
        let resp = client.get(&url).send().await?.error_for_status()?;
        let bytes = resp.bytes().await?;
        let target_dir = dest_dir.join(&folder);
        if force_update && target_dir.exists() {
            let _ = fs::remove_dir_all(&target_dir);
        }
        let tmp_tar = dest_dir.join(&archive_name);
        fs::write(&tmp_tar, &bytes)?;
        let status = std::process::Command::new("tar")
            .args(["-xzf"])
            .arg(&tmp_tar)
            .arg("-C")
            .arg(&dest_dir)
            .status()?;
        let _ = fs::remove_file(&tmp_tar);
        if !status.success() {
            println!();
            anyhow::bail!("Failed to extract {archive_name}");
        }
        let _ = nioxs_engine::lora::ensure_gguf_adapter_file(&target_dir);
        invalidate_lora_prefix_cache(&folder);
    }
    nioxs_engine::lora::clear_lora_cache();
    println!("\r\x1b[2KPulled {total} Mink LoRAs.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mink_teach_retrieve_and_forget() {
        let dir = std::env::temp_dir().join(format!("nioxs_mink_test_{}", unix_now()));
        let mem_file = dir.join("mink_memory.jsonl");
        let _ = fs::remove_dir_all(&dir);

        let m1 = append_memory(
            &mem_file,
            "global",
            "axum 0.8 route syntax",
            "In axum 0.8, use /{id} path params instead of /:id.",
            "teach",
            true,
        )
        .unwrap();
        assert_eq!(m1.id, 1);

        let hits = retrieve_memories(&mem_file, "How do I write an axum 0.8 route?", 3);
        assert_eq!(hits.len(), 1);
        assert!(hits[0].content.contains("/{id}"));

        let removed = forget_memories(&mem_file, "1").unwrap();
        assert_eq!(removed, 1);
        assert!(load_memories(&mem_file).is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_looks_like_code_task() {
        assert!(!looks_like_code_task(
            "Hello, how are you today?",
            "I am doing well!"
        ));
        assert!(looks_like_code_task(
            "Write a Python function fib(n)",
            "def fib(n): ..."
        ));
    }

    #[test]
    fn test_extract_natural_teaching() {
        let hit = extract_natural_teaching("Remember that my favorite language is Rust");
        assert_eq!(
            hit,
            Some((
                "my favorite language".to_string(),
                "my favorite language is Rust".to_string()
            ))
        );
        assert!(extract_natural_teaching("What is my favorite language?").is_none());
    }

    #[test]
    fn test_extract_tool_call() {
        let sample = "Let me check that.\n<tool name=\"read_file\">Cargo.toml</tool>";
        assert_eq!(
            extract_tool_call(sample),
            Some(("read_file".to_string(), "Cargo.toml".to_string()))
        );
        let py = "<tool name='run_python'>print(2 + 2)</tool>";
        assert_eq!(
            extract_tool_call(py),
            Some(("run_python".to_string(), "print(2 + 2)".to_string()))
        );
        assert!(extract_tool_call("No tool tag here.").is_none());
    }

    #[test]
    fn test_web_healed_memory_ttl() {
        let now = unix_now();
        let fresh_web = MinkMemory {
            id: 1,
            scope: "global".into(),
            trigger: "latest rust".into(),
            content: "1.100.0".into(),
            source: "web_healed".into(),
            verified: true,
            created_at: now.saturating_sub(60),
        };
        let stale_web = MinkMemory {
            created_at: now.saturating_sub(WEB_MEMORY_TTL_SECS + 10),
            ..fresh_web.clone()
        };
        let perm_teach = MinkMemory {
            source: "teach".into(),
            created_at: now.saturating_sub(WEB_MEMORY_TTL_SECS * 90),
            ..fresh_web.clone()
        };
        assert!(is_memory_fresh(&fresh_web, now));
        assert!(!is_memory_fresh(&stale_web, now));
        assert!(is_memory_fresh(&perm_teach, now));
    }

    #[test]
    fn test_mink_lora_packs_cover_all_60_domains() {
        for tier in ["mink", "mink-xs"] {
            let packs = mink_lora_packs(tier);
            let total: usize = packs.iter().map(|(_, _, _, d)| d.len()).sum();
            assert_eq!(total, 60, "expected 60 domains for {tier}");
        }
    }

    #[test]
    fn test_looks_like_knowledge_gap_avoids_tech_false_positive() {
        assert!(!looks_like_knowledge_gap(
            "Node.js may not be the best choice for real-time data processing."
        ));
        assert!(looks_like_knowledge_gap(
            "I do not have access to real-time information."
        ));
    }

    #[test]
    fn test_looks_like_python_code() {
        assert!(looks_like_python_code(
            "def has_close_elements(numbers: List[float], threshold: float) -> bool:"
        ));
        assert!(looks_like_python_code(
            "Write a function. Must pass:\nassert foo(1) == 2"
        ));
        assert!(!looks_like_python_code("what do you think of nodejs?"));
    }

    #[test]
    fn test_looks_like_code_prompt_and_extract_body() {
        assert!(looks_like_code_task(
            "Write a Python function add(a, b) returning a + b.",
            ""
        ));
        assert!(!looks_like_code_task("What do you think of Node.js?", ""));
        assert_eq!(
            extract_python_code_body("<think>\nplan\n</think>\n```py\ndef f():\n    return 1\n```"),
            "def f():\n    return 1"
        );
        assert_eq!(
            extract_python_code_body("```\nx = 42\n```\ntrailing note"),
            "x = 42"
        );
    }
}
