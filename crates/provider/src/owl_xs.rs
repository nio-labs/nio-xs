//! Owl XS (`vMicroLM Atlas`) CLI runner: 135M non-coding world-knowledge,
//! financial/data analysis (with deterministic Rust CSV/Math Guard), and storytelling.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use nioxs_engine::{AstEngine, DevicePreference};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OwlFolio {
    Kids,
    Encyclopedia,
    Finance,
    Analyst,
    Novel,
    Romance,
}

impl OwlFolio {
    pub fn slug(self) -> &'static str {
        match self {
            Self::Kids => "folio-kids",
            Self::Encyclopedia => "folio-encyclopedia",
            Self::Finance => "folio-finance",
            Self::Analyst => "folio-analyst",
            Self::Novel => "folio-novel",
            Self::Romance => "folio-romance",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Kids => "Kids Folio",
            Self::Encyclopedia => "Encyclopedia Folio",
            Self::Finance => "Finance Folio",
            Self::Analyst => "Analyst Folio",
            Self::Novel => "Novel Folio",
            Self::Romance => "Romance Folio",
        }
    }

    pub fn system_prompt(self) -> &'static str {
        match self {
            Self::Kids => {
                "You are Owl (Kids Folio), a warm children's storyteller created by Nio Labs. Write strictly in English."
            }
            Self::Encyclopedia => {
                "You are Owl (Encyclopedia Folio), created by Nio Labs. Answer strictly in English from the provided passage or context. If the context does not contain the answer, say 'Not supported by passage.'"
            }
            Self::Finance => {
                "You are Owl (Finance Folio), created by Nio Labs. Analyze the financial data accurately in English using only verified numbers from [Atlas Math Guard] and the provided context."
            }
            Self::Analyst => {
                "You are Owl (Analyst Folio), created by Nio Labs. Write structured, objective analysis strictly in English."
            }
            Self::Novel => {
                "You are Owl (Novel Folio), created by Nio Labs. Write vivid, emotionally grounded fiction strictly in English, consistent with any provided Story Bible."
            }
            Self::Romance => {
                "You are Owl (Romance Folio), created by Nio Labs. Write emotionally grounded dialogue and narrative prose strictly in English."
            }
        }
    }
}

pub fn parse_folio_flag(flag: &str) -> Option<OwlFolio> {
    match flag.trim().to_ascii_lowercase().as_str() {
        "kids" | "folio-kids" | "story" => Some(OwlFolio::Kids),
        "encyclopedia" | "folio-encyclopedia" | "wiki" | "knowledge" => {
            Some(OwlFolio::Encyclopedia)
        }
        "finance" | "folio-finance" | "csv" => Some(OwlFolio::Finance),
        "analyst" | "folio-analyst" => Some(OwlFolio::Analyst),
        "novel" | "folio-novel" | "fiction" => Some(OwlFolio::Novel),
        "romance" | "folio-romance" => Some(OwlFolio::Romance),
        _ => None,
    }
}

pub fn parse_route_and_chapters(raw: &str) -> (OwlFolio, usize) {
    let mut folio: Option<OwlFolio> = None;
    let mut chapters: Option<usize> = None;
    for part in raw.split_whitespace() {
        let alpha = part
            .trim_matches(|c: char| !c.is_ascii_alphanumeric())
            .to_ascii_lowercase();
        if folio.is_none() {
            folio = match alpha.as_str() {
                "kids" => Some(OwlFolio::Kids),
                "finance" => Some(OwlFolio::Finance),
                "analyst" => Some(OwlFolio::Analyst),
                "novel" => Some(OwlFolio::Novel),
                "romance" => Some(OwlFolio::Romance),
                "encyclopedia" => Some(OwlFolio::Encyclopedia),
                _ => None,
            };
        }
        if chapters.is_none() {
            if let Ok(n) = part
                .trim_matches(|c: char| !c.is_ascii_digit())
                .parse::<usize>()
            {
                chapters = Some(n.clamp(1, 20));
            }
        }
    }
    let folio = folio.unwrap_or(OwlFolio::Encyclopedia);
    let chapters = chapters.unwrap_or(1);
    let effective_chapters =
        if matches!(folio, OwlFolio::Kids | OwlFolio::Novel | OwlFolio::Romance) {
            chapters
        } else {
            1
        };
    (folio, effective_chapters)
}

fn infer_fallback_folio(prompt: &str, raw_tail: &str) -> OwlFolio {
    let p = prompt.to_ascii_lowercase();
    let r = raw_tail.to_ascii_lowercase();
    if p.contains("bedtime")
        || p.contains("for kids")
        || p.contains("children")
        || p.contains("5-year-old")
    {
        return OwlFolio::Kids;
    }
    if p.contains("romance") || p.contains("love story") {
        return OwlFolio::Romance;
    }
    if p.contains("story")
        || p.contains("novel")
        || p.contains("chapter")
        || p.contains("tale")
        || p.contains("fiction")
        || r.contains("chapter ")
        || r.contains("title:")
        || r.contains("once upon")
    {
        return OwlFolio::Novel;
    }
    if p.contains("revenue")
        || p.contains("margin")
        || p.contains("balance sheet")
        || p.contains("stock")
    {
        return OwlFolio::Finance;
    }
    OwlFolio::Encyclopedia
}

async fn route_folio_and_chapters(
    engine: &mut AstEngine,
    prompt: &str,
    verbose: bool,
) -> (OwlFolio, usize) {
    let route_prompt = format!(
        "<|im_start|>system\nClassify the request as '<mode> <chapters>' where mode is kids, encyclopedia, finance, analyst, novel, or romance, and chapters is 1 (or 2-20 for multi-chapter stories).<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\nMode: "
    );
    let Ok(mut rx) = engine.generate_stream(route_prompt, 6, 0.0, 1.0).await else {
        return (infer_fallback_folio(prompt, ""), 1);
    };
    let mut raw = String::new();
    while let Some(chunk) = rx.recv().await {
        raw.push_str(&chunk);
    }
    let tail = raw.rsplit("Mode:").next().unwrap_or(&raw);
    if verbose {
        eprintln!("\x1b[1;35m[Owl Route]\x1b[0m raw={tail:?}");
    }
    let has_explicit_mode = tail.split_whitespace().any(|part| {
        matches!(
            part.trim_matches(|c: char| !c.is_ascii_alphanumeric())
                .to_ascii_lowercase()
                .as_str(),
            "kids" | "finance" | "analyst" | "novel" | "romance" | "encyclopedia"
        )
    });
    let (mut folio, ch) = parse_route_and_chapters(tail);
    if !has_explicit_mode {
        folio = infer_fallback_folio(prompt, tail);
    }
    (folio, ch)
}

pub fn strip_leading_chapter_heading(text: &str) -> String {
    let mut rest = text.trim_start();
    loop {
        let first_line = rest.lines().next().unwrap_or("");
        let norm = first_line
            .trim_start_matches(['#', '*', ' '])
            .to_ascii_lowercase();
        let is_scaffolding = norm.starts_with("chapter ")
            || norm.starts_with("[story bible")
            || norm.starts_with("[last scene");
        if is_scaffolding && !first_line.is_empty() {
            rest = rest[first_line.len()..].trim_start_matches(['\r', '\n', ' ']);
        } else {
            break;
        }
    }
    rest.to_string()
}

pub fn trim_to_clean_chapter_end(text: &str) -> String {
    let mut kept_lines = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let norm = line
            .trim_start_matches(['#', '*', ' '])
            .to_ascii_lowercase();
        if idx > 0 && norm.starts_with("chapter ") {
            break;
        }
        kept_lines.push(line);
    }
    let joined = kept_lines.join("\n");
    let trimmed = joined.trim_end();
    if trimmed.is_empty() {
        return String::new();
    }
    let last_char = trimmed.chars().last().unwrap_or(' ');
    if matches!(last_char, '.' | '!' | '?' | '"' | '”') {
        return trimmed.to_string();
    }
    if let Some(pos) = trimmed.rfind(['.', '!', '?']) {
        let after = &trimmed[pos + 1..];
        let quote_len = after
            .chars()
            .next()
            .filter(|c| matches!(c, '"' | '”' | '\'' | '’'))
            .map(|c| c.len_utf8())
            .unwrap_or(0);
        return trimmed[..pos + 1 + quote_len].to_string();
    }
    trimmed.to_string()
}

pub fn extract_chapter_beat(story_bible: &str, ch: usize) -> String {
    let prefix_num = format!("{ch}.");
    let prefix_ch = format!("chapter {ch}");
    let mut lines = Vec::new();
    for line in story_bible.lines() {
        let low = line
            .trim_start_matches(['#', '*', '-', ' '])
            .to_ascii_lowercase();
        let is_any_ch = low.starts_with("chapter ")
            || low
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_digit() && low.contains('.'));
        if !is_any_ch || low.starts_with(&prefix_num) || low.starts_with(&prefix_ch) {
            lines.push(line);
        }
    }
    lines.join("\n")
}

struct LlamaServerSession {
    child: std::process::Child,
    base_url: String,
    client: reqwest::Client,
}

impl Drop for LlamaServerSession {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn find_llama_server_bin() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("NIOXS_LLAMA_SERVER") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    let candidate = home.join(".nioxs/bin/llama-runner/llama-server");
    candidate.is_file().then_some(candidate)
}

impl LlamaServerSession {
    async fn start(model_path: &Path, lora_dir: Option<&Path>) -> Result<Self> {
        let bin = find_llama_server_bin()
            .ok_or_else(|| anyhow::anyhow!("llama-server binary not found"))?;
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let port = listener.local_addr()?.port();
        drop(listener);

        let mut cmd = std::process::Command::new(&bin);
        cmd.args([
            "-m",
            model_path.to_str().unwrap_or_default(),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "-c",
            "4096",
            "-ngl",
            "0",
            "--log-disable",
        ]);
        if let Some(ldir) = lora_dir {
            if let Some(gguf) = nioxs_engine::lora::ensure_gguf_adapter_file(ldir) {
                cmd.arg("--lora").arg(gguf.to_str().unwrap_or_default());
            }
        }
        if let Some(lib_dir) = bin.parent() {
            let existing = std::env::var_os("LD_LIBRARY_PATH").unwrap_or_default();
            let mut paths = vec![
                lib_dir.to_path_buf(),
                lib_dir.join("usr/lib/x86_64-linux-gnu"),
            ];
            paths.extend(std::env::split_paths(&existing));
            if let Ok(joined) = std::env::join_paths(paths) {
                cmd.env("LD_LIBRARY_PATH", joined);
            }
        }
        cmd.stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());

        let child = cmd.spawn().context("Failed to spawn llama-server")?;
        let base_url = format!("http://127.0.0.1:{port}");
        let client = reqwest::Client::new();
        let sess = Self {
            child,
            base_url,
            client,
        };

        let health_url = format!("{}/health", sess.base_url);
        for _ in 0..150 {
            if let Ok(resp) = sess.client.get(&health_url).send().await {
                if resp.status().is_success() {
                    return Ok(sess);
                }
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
        anyhow::bail!("llama-server did not become ready within 15s")
    }

    async fn stream_completion(
        &self,
        prompt: &str,
        max_tokens: usize,
        temperature: f64,
        top_p: f64,
    ) -> Result<tokio::sync::mpsc::Receiver<String>> {
        use futures_util::StreamExt;

        let url = format!("{}/completion", self.base_url);
        let body = serde_json::json!({
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": 40,
            "repeat_penalty": 1.15,
            "cache_prompt": true,
            "stream": true,
            "stop": ["<|im_end|>"]
        });
        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await?
            .error_for_status()?;

        let (tx, rx) = tokio::sync::mpsc::channel(64);
        tokio::spawn(async move {
            let mut stream = resp.bytes_stream();
            let mut buf = String::new();
            while let Some(item) = stream.next().await {
                let Ok(bytes) = item else { break };
                buf.push_str(&String::from_utf8_lossy(&bytes));
                while let Some(nl) = buf.find('\n') {
                    let line = buf[..nl].trim().to_string();
                    buf.drain(..=nl);
                    if let Some(json_str) = line.strip_prefix("data: ") {
                        if let Ok(val) = serde_json::from_str::<serde_json::Value>(json_str) {
                            if let Some(c) = val.get("content").and_then(|v| v.as_str()) {
                                if !c.is_empty() && tx.send(c.to_string()).await.is_err() {
                                    return;
                                }
                            }
                            if val.get("stop").and_then(|v| v.as_bool()) == Some(true) {
                                return;
                            }
                        }
                    }
                }
            }
        });
        Ok(rx)
    }
}

async fn run_multi_chapter(
    engine: &mut AstEngine,
    model_path: &Path,
    lora_path: Option<&Path>,
    folio: OwlFolio,
    prompt: &str,
    context_block: &str,
    chapters: usize,
    max_tokens_per_chapter: usize,
) -> Result<()> {
    let server = LlamaServerSession::start(model_path, lora_path).await.ok();
    let bible_prompt = format!(
        "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}Create a concise Story Bible (characters, setting) and a numbered {chapters}-chapter outline in English for:\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
        folio.system_prompt(),
        if context_block.is_empty() {
            String::new()
        } else {
            format!("Context:\n{context_block}\n\n")
        }
    );
    let mut bible_rx = if let Some(ref srv) = server {
        srv.stream_completion(&bible_prompt, 384, 0.35, 0.85)
            .await?
    } else {
        engine
            .generate_stream(bible_prompt, 384, 0.35, 0.85)
            .await?
    };
    let mut story_bible = String::new();
    while let Some(chunk) = bible_rx.recv().await {
        story_bible.push_str(&chunk);
    }

    let mut prev_ending = String::new();
    for ch in 1..=chapters {
        println!("\n## Chapter {ch}\n");
        let _ = std::io::Write::flush(&mut std::io::stdout());
        let scoped_bible = extract_chapter_beat(&story_bible, ch);
        let ch_prompt = if ch == 1 {
            format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n[Story Bible & Current Beat]\n{scoped_bible}\n\nWrite ONLY Chapter 1 of {chapters} in 2-3 complete paragraphs ending on a finished sentence (no chapter heading, strictly in English).<|im_end|>\n<|im_start|>assistant\n",
                folio.system_prompt()
            )
        } else {
            format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n[Story Bible & Current Beat]\n{scoped_bible}\n\n[Last Scene]\n{prev_ending}\n\nContinue immediately after [Last Scene] with ONLY Chapter {ch} of {chapters} in 2-3 complete paragraphs ending on a finished sentence (no chapter heading, strictly in English, do not repeat earlier text).<|im_end|>\n<|im_start|>assistant\n",
                folio.system_prompt()
            )
        };
        let mut ch_rx = if let Some(ref srv) = server {
            srv.stream_completion(&ch_prompt, max_tokens_per_chapter, 0.55, 0.85)
                .await?
        } else {
            engine
                .generate_stream(ch_prompt, max_tokens_per_chapter, 0.55, 0.85)
                .await?
        };
        let mut pending = String::new();
        let mut chapter_text = String::new();
        let mut header_done = false;
        let mut hit_next_chapter = false;

        while let Some(chunk) = ch_rx.recv().await {
            if hit_next_chapter {
                continue;
            }
            pending.push_str(&chunk);
            if !header_done {
                if pending.contains('\n') || pending.len() >= 80 {
                    pending = strip_leading_chapter_heading(&pending);
                    header_done = true;
                } else {
                    continue;
                }
            }
            // Stop cleanly if the model starts a subsequent chapter heading mid-stream.
            if let Some(nl) = pending.find('\n') {
                let after = pending[nl + 1..]
                    .trim_start_matches(['#', '*', ' '])
                    .to_ascii_lowercase();
                if after.starts_with("chapter ") {
                    let before = &pending[..nl];
                    let clean_tail = trim_to_clean_chapter_end(before);
                    if !clean_tail.is_empty() {
                        print!("{clean_tail}");
                        let _ = std::io::Write::flush(&mut std::io::stdout());
                        chapter_text.push_str(&clean_tail);
                    }
                    pending.clear();
                    hit_next_chapter = true;
                    continue;
                }
            }
            // Stream word-by-word once we know there is no subsequent chapter heading on the current line.
            if let Some(nl) = pending.find('\n') {
                let word_chunk: String = pending.drain(..=nl).collect();
                print!("{word_chunk}");
                let _ = std::io::Write::flush(&mut std::io::stdout());
                chapter_text.push_str(&word_chunk);
            } else if let Some(sp) = pending.rfind(' ') {
                let word_chunk: String = pending.drain(..=sp).collect();
                print!("{word_chunk}");
                let _ = std::io::Write::flush(&mut std::io::stdout());
                chapter_text.push_str(&word_chunk);
            }
        }
        if !hit_next_chapter && !pending.is_empty() {
            let candidate = if header_done {
                pending.trim_end().to_string()
            } else {
                strip_leading_chapter_heading(&pending)
                    .trim_end()
                    .to_string()
            };
            let ends_cleanly = candidate
                .chars()
                .last()
                .is_some_and(|c| matches!(c, '.' | '!' | '?' | '"' | '”'));
            let tail = if ends_cleanly {
                candidate
            } else if let Some(pos) = candidate.rfind(['.', '!', '?']) {
                trim_to_clean_chapter_end(&candidate[..=pos])
            } else if chapter_text.is_empty() {
                candidate
            } else {
                String::new()
            };
            if !tail.is_empty() {
                print!("{tail}");
                let _ = std::io::Write::flush(&mut std::io::stdout());
                chapter_text.push_str(&tail);
            }
        }
        println!();

        let tail_start = chapter_text
            .char_indices()
            .rev()
            .nth(500)
            .map(|(idx, _)| idx)
            .unwrap_or(0);
        prev_ending = chapter_text[tail_start..].to_string();
    }
    Ok(())
}

/// Deterministic Rust CSV/numeric evaluator for Finance Folio so 135M never relies on mental math.
pub fn compute_csv_guard(input: &str) -> Option<String> {
    let lines: Vec<&str> = input
        .lines()
        .flat_map(|l| l.split('|'))
        .map(str::trim)
        .filter(|l| l.contains(','))
        .collect();
    if lines.len() < 2 {
        return None;
    }

    let headers: Vec<&str> = lines[0].split(',').map(str::trim).collect();
    if headers.len() < 2 {
        return None;
    }

    let mut col_sums = vec![0.0_f64; headers.len()];
    let mut col_counts = vec![0_usize; headers.len()];
    let mut row_notes = Vec::new();

    for line in &lines[1..] {
        let cells: Vec<&str> = line.split(',').map(str::trim).collect();
        if cells.len() != headers.len() {
            continue;
        }
        let mut parsed_vals = Vec::new();
        for (idx, cell) in cells.iter().enumerate().skip(1) {
            let cleaned: String = cell
                .chars()
                .filter(|c| c.is_ascii_digit() || *c == '.' || *c == '-')
                .collect();
            if let Ok(v) = cleaned.parse::<f64>() {
                col_sums[idx] += v;
                col_counts[idx] += 1;
                parsed_vals.push((headers[idx], *cell, v));
            }
        }
        if !parsed_vals.is_empty() {
            let row_sum: f64 = parsed_vals.iter().map(|(_, _, v)| *v).sum();
            row_notes.push(format!("- {}: row_sum={:.2}", cells[0], row_sum));
        }
    }

    if row_notes.is_empty() {
        return None;
    }

    let mut summary = String::from("[Atlas Math Guard — Verified Calculations]\n");
    for idx in 1..headers.len() {
        if col_counts[idx] > 0 {
            let avg = col_sums[idx] / col_counts[idx] as f64;
            summary.push_str(&format!(
                "- {} (n={}): sum={:.2}, avg={:.2}\n",
                headers[idx], col_counts[idx], col_sums[idx], avg
            ));
        }
    }
    for note in row_notes {
        summary.push_str(&note);
        summary.push('\n');
    }
    Some(summary)
}

fn resolve_owl_paths(models_dir: &Path, is_xs: bool) -> Result<(PathBuf, PathBuf)> {
    if is_xs {
        if !models_dir.join("owl-xs-135m-q4_k_m.gguf").is_file()
            || !models_dir.join("orca-xs-tokenizer.json").is_file()
        {
            eprintln!(
                "\x1b[1;36m[Owl XS]\x1b[0m Auto-pulling owl-xs-135m & orca-xs-tokenizer.json..."
            );
            if let Err(e) = nioxs_artifacts::ensure_model_ready("owl-xs-135m", None) {
                eprintln!("\x1b[1;33m[Owl XS]\x1b[0m Auto-pull warning: {e}");
            }
        }
        let tok = [models_dir.join("orca-xs-tokenizer.json")]
            .into_iter()
            .find(|p| p.is_file())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Could not locate orca-xs-tokenizer.json in {} (run `nioxs pull owl-xs`)",
                    models_dir.display()
                )
            })?;
        let model = [models_dir.join("owl-xs-135m-q4_k_m.gguf")]
            .into_iter()
            .find(|p| p.is_file())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Could not locate owl-xs-135m-q4_k_m.gguf in {} (run `nioxs pull owl-xs`)",
                    models_dir.display()
                )
            })?;
        return Ok((model, tok));
    }

    let has_owl_base = models_dir.join("owl-0.5b-q4_k_m.gguf").is_file()
        || models_dir.join("owl-0.5b-iq3_xxs.gguf").is_file();
    if !has_owl_base
        || (!models_dir.join("orca-tokenizer.json").is_file()
            && !models_dir.join("tiger-tokenizer.json").is_file())
    {
        eprintln!("\x1b[1;36m[Owl]\x1b[0m Auto-pulling owl-0.5b-q4_k_m & orca-tokenizer.json...");
        if let Err(e) = nioxs_artifacts::ensure_model_ready("owl-0.5b-q4_k_m", None) {
            eprintln!("\x1b[1;33m[Owl]\x1b[0m Auto-pull warning: {e}");
        }
    }

    let tok = [
        models_dir.join("orca-tokenizer.json"),
        models_dir.join("tiger-tokenizer.json"),
    ]
    .into_iter()
    .find(|p| p.is_file())
    .ok_or_else(|| {
        anyhow::anyhow!(
            "Could not locate orca-tokenizer.json in {}",
            models_dir.display()
        )
    })?;
    let model = [
        models_dir.join("owl-0.5b-q4_k_m.gguf"),
        models_dir.join("owl-0.5b-iq3_xxs.gguf"),
    ]
    .into_iter()
    .find(|p| p.is_file())
    .ok_or_else(|| {
        anyhow::anyhow!(
            "Could not locate owl-0.5b-q4_k_m.gguf or owl-0.5b-iq3_xxs.gguf in {}",
            models_dir.display()
        )
    })?;
    Ok((model, tok))
}

fn resolve_folio_lora(models_dir: &Path, folio: OwlFolio, is_xs: bool) -> Option<PathBuf> {
    let base = if is_xs {
        models_dir
            .join("owl_xs_loras")
            .join(format!("owl-xs-135m.{}", folio.slug()))
    } else {
        models_dir
            .join("owl_05b_loras")
            .join(format!("owl-0.5b.{}", folio.slug()))
    };
    if base.is_dir() { Some(base) } else { None }
}

pub fn extract_atlas_query_terms(query: &str) -> Vec<String> {
    const STOP: &[&str] = &[
        "the", "and", "for", "that", "this", "with", "from", "what", "who", "when", "where", "why",
        "how", "was", "were", "are", "is", "can", "you", "tell", "about", "explain", "does", "did",
        "built", "make", "made",
    ];
    query
        .split(|c: char| !c.is_ascii_alphanumeric())
        .map(|w| w.to_ascii_lowercase())
        .filter(|w| w.len() >= 3 && !STOP.contains(&w.as_str()))
        .collect()
}

pub fn retrieve_atlas_core(models_dir: &Path, query: &str, top_k: usize) -> Option<Vec<String>> {
    use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};

    let titles_path = models_dir.join("atlas-core.titles");
    let dat_path = models_dir.join("atlas-core.dat");
    if !titles_path.is_file() || !dat_path.is_file() {
        return None;
    }

    let terms = extract_atlas_query_terms(query);
    if terms.is_empty() {
        return Some(Vec::new());
    }

    let q_low = query.to_ascii_lowercase();
    let tf = std::fs::File::open(&titles_path).ok()?;
    let reader = BufReader::new(tf);
    let mut scored: Vec<(usize, u64, usize)> = Vec::new();

    for line in reader.lines().map_while(|l| l.ok()) {
        let mut parts = line.splitn(3, '\t');
        let (Some(off_s), Some(len_s), Some(title)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let t_low = title.to_ascii_lowercase();
        let mut score = 0usize;
        for term in &terms {
            if t_low.contains(term.as_str()) {
                score += if t_low == *term { 5 } else { 2 };
            }
        }
        if score > 0 && q_low.contains(&t_low) && t_low.len() >= 4 {
            score += 4;
        }
        if score > 0 {
            if let (Ok(off), Ok(len)) = (off_s.parse::<u64>(), len_s.parse::<usize>()) {
                scored.push((score, off, len));
            }
        }
    }

    scored.sort_by(|a, b| b.0.cmp(&a.0));
    let mut df = std::fs::File::open(&dat_path).ok()?;
    let mut passages = Vec::new();
    for (_, off, len) in scored.into_iter().take(top_k) {
        if df.seek(SeekFrom::Start(off)).is_ok() {
            let mut buf = vec![0u8; len.min(4096)];
            if df.read_exact(&mut buf).is_ok() {
                passages.push(String::from_utf8_lossy(&buf).trim().to_string());
            }
        }
    }
    Some(passages)
}

pub async fn pull_lora_pack(target: &str, force_update: bool) -> Result<()> {
    let models_dir = nioxs_artifacts::resolve_models_dir();
    let (release_tag, dest_subdir, prefix, names): (&str, &str, &str, &[&str]) = match target {
        "owl" => (
            "v0.8.0",
            "owl_05b_loras",
            "owl-0.5b",
            &[
                "folio-kids",
                "folio-encyclopedia",
                "folio-finance",
                "folio-analyst",
                "folio-novel",
                "folio-romance",
            ],
        ),
        "owl-xs" => (
            "v0.8.0",
            "owl_xs_loras",
            "owl-xs-135m",
            &[
                "folio-kids",
                "folio-encyclopedia",
                "folio-finance",
                "folio-analyst",
                "folio-novel",
                "folio-romance",
            ],
        ),
        _ => return Ok(()),
    };

    let dest_dir = models_dir.join(dest_subdir);
    std::fs::create_dir_all(&dest_dir)?;
    let client = reqwest::Client::new();

    for name in names {
        let folder = format!("{prefix}.{name}");
        if !force_update && dest_dir.join(&folder).is_dir() {
            continue;
        }
        let archive_name = format!("{folder}.tar.gz");
        let url = format!(
            "https://github.com/nio-labs/nio-xs-models/releases/download/{release_tag}/{archive_name}"
        );
        println!("Pulling LoRA {archive_name} ({release_tag})...");
        let resp = client.get(&url).send().await?.error_for_status()?;
        let bytes = resp.bytes().await?;
        let tmp_tar = dest_dir.join(&archive_name);
        std::fs::write(&tmp_tar, &bytes)?;
        let status = std::process::Command::new("tar")
            .args(["-xzf"])
            .arg(&tmp_tar)
            .arg("-C")
            .arg(&dest_dir)
            .status()?;
        let _ = std::fs::remove_file(&tmp_tar);
        if !status.success() {
            anyhow::bail!("Failed to extract {archive_name}");
        }
    }
    Ok(())
}

pub async fn run_owl_xs_cli(args: Vec<String>) -> Result<()> {
    run_owl_cli(true, args).await
}

pub async fn run_owl_cli(is_xs: bool, args: Vec<String>) -> Result<()> {
    let mut explicit_folio: Option<OwlFolio> = None;
    let mut explicit_chapters: Option<usize> = None;
    let mut context_parts: Vec<String> = Vec::new();
    let mut prompt_parts: Vec<String> = Vec::new();
    let mut max_tokens: usize = 1024;
    let mut verbose = false;
    let mut force_web = false;
    let mut device_pref = DevicePreference::Auto;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: nioxs owl [--kids|--encyclopedia|--finance|--novel] [--chapters <N>] [--web] [--folio <name>] [--context <text>] [--file <path>] [-n <max_tokens>] [--verbose] <prompt>"
                );
                return Ok(());
            }
            "--kids" => explicit_folio = Some(OwlFolio::Kids),
            "--encyclopedia" | "--wiki" => explicit_folio = Some(OwlFolio::Encyclopedia),
            "--finance" => explicit_folio = Some(OwlFolio::Finance),
            "--analyst" => explicit_folio = Some(OwlFolio::Analyst),
            "--novel" => explicit_folio = Some(OwlFolio::Novel),
            "--romance" => explicit_folio = Some(OwlFolio::Romance),
            "--web" => force_web = true,
            "--verbose" | "-v" => verbose = true,
            "--cpu" => device_pref = DevicePreference::Cpu,
            "--gpu" => device_pref = DevicePreference::Gpu,
            "--auto" => device_pref = DevicePreference::Auto,
            "--chapters" if i + 1 < args.len() => {
                i += 1;
                if let Ok(n) = args[i].parse::<usize>() {
                    explicit_chapters = Some(n.clamp(1, 20));
                }
            }
            "--folio" if i + 1 < args.len() => {
                i += 1;
                explicit_folio = parse_folio_flag(&args[i]);
            }
            "--context" if i + 1 < args.len() => {
                i += 1;
                context_parts.push(args[i].clone());
            }
            "--file" if i + 1 < args.len() => {
                i += 1;
                let data = std::fs::read_to_string(&args[i])
                    .with_context(|| format!("Failed to read --file {}", args[i]))?;
                context_parts.push(data);
            }
            "--max-tokens" | "-n" if i + 1 < args.len() => {
                i += 1;
                max_tokens = args[i].parse::<usize>().unwrap_or(512);
            }
            other => prompt_parts.push(other.to_string()),
        }
        i += 1;
    }

    let prompt = prompt_parts.join(" ");
    if prompt.trim().is_empty() {
        anyhow::bail!("Empty prompt. Usage: nioxs owl-xs <prompt>");
    }

    let context_block = context_parts.join("\n\n");
    let combined_for_csv = if context_block.is_empty() {
        prompt.as_str()
    } else {
        context_block.as_str()
    };
    let csv_guard = compute_csv_guard(combined_for_csv);
    let models_dir = nioxs_artifacts::resolve_models_dir();
    let (model_path, tok_path) = resolve_owl_paths(&models_dir, is_xs)?;

    let mut engine = AstEngine::from_paths(model_path.clone(), tok_path);
    engine.set_device_preference(device_pref);

    let (folio, chapters) = match (explicit_folio, explicit_chapters) {
        (Some(f), Some(c)) => (f, c),
        (Some(f), None) => {
            if matches!(f, OwlFolio::Kids | OwlFolio::Novel | OwlFolio::Romance) {
                let (_, dyn_ch) = route_folio_and_chapters(&mut engine, &prompt, verbose).await;
                (f, dyn_ch)
            } else {
                (f, 1)
            }
        }
        (None, Some(c)) if csv_guard.is_some() => (OwlFolio::Finance, c),
        (None, None) if csv_guard.is_some() => (OwlFolio::Finance, 1),
        (None, c_opt) => {
            let (mut f, dyn_ch) = route_folio_and_chapters(&mut engine, &prompt, verbose).await;
            let ch = c_opt.unwrap_or(dyn_ch);
            if ch > 1 && !matches!(f, OwlFolio::Kids | OwlFolio::Novel | OwlFolio::Romance) {
                f = OwlFolio::Novel;
            }
            (f, ch)
        }
    };
    let mut lora_path = resolve_folio_lora(&models_dir, folio, is_xs);
    if lora_path.is_none() {
        let pack_name = if is_xs { "owl-xs" } else { "owl" };
        eprintln!("\x1b[1;36m[Owl]\x1b[0m Auto-pulling {pack_name} Folio LoRA pack...");
        if let Err(e) = pull_lora_pack(pack_name, false).await {
            eprintln!("\x1b[1;33m[Owl]\x1b[0m LoRA auto-pull warning: {e}");
        }
        lora_path = resolve_folio_lora(&models_dir, folio, is_xs);
    }

    if verbose {
        let tier_label = if is_xs { "Owl XS" } else { "Owl 0.5B IQ3" };
        eprintln!(
            "\x1b[1;36m[{tier_label}]\x1b[0m Mode: {} ({chapters} ch) | Base: {} | LoRA: {}",
            folio.label(),
            model_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("owl"),
            lora_path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "none (base)".to_string())
        );
    }

    if let Some(ref lp) = lora_path {
        let _ = engine.attach_lora_head(&lp.to_string_lossy()).await;
    }

    if chapters > 1 {
        return run_multi_chapter(
            &mut engine,
            &model_path,
            lora_path.as_deref(),
            folio,
            &prompt,
            &context_block,
            chapters,
            max_tokens,
        )
        .await;
    }

    let mut atlas_retrieved = false;
    let mut atlas_passages: Vec<String> = Vec::new();
    let mut web_block = String::new();
    if (folio == OwlFolio::Encyclopedia && context_block.is_empty()) || force_web {
        if !force_web {
            if let Some(passages) = retrieve_atlas_core(&models_dir, &prompt, 3) {
                if !passages.is_empty() {
                    if verbose {
                        eprintln!(
                            "\x1b[1;32m[Owl Atlas]\x1b[0m Retrieved {} passage(s) from atlas-core",
                            passages.len()
                        );
                    }
                    atlas_retrieved = true;
                    atlas_passages = passages;
                }
            }
        }
        if !atlas_retrieved {
            if verbose {
                eprintln!("\x1b[1;36m[Owl Web Scout]\x1b[0m Searching web for: {prompt}");
            }
            let web_out = crate::mink::execute_tool("web_search", &prompt).await;
            if !web_out.trim().is_empty() && !web_out.starts_with("web_search error") {
                atlas_retrieved = true;
                web_block = format!("[Owl Web Scout — Live Search Results]\n{web_out}\n\n");
            } else if !force_web {
                if verbose {
                    eprintln!(
                        "\x1b[1;33m[Atlas Fact Guard]\x1b[0m No matching entry in atlas-core or Web Scout."
                    );
                }
                println!("Not supported by local Atlas Knowledge Folio.");
                return Ok(());
            }
        }
    }

    let mut user_msg = String::new();
    if let Some(ref guard) = csv_guard {
        user_msg.push_str(guard);
        user_msg.push('\n');
    }
    if !atlas_passages.is_empty() {
        user_msg.push_str("[Atlas Knowledge Folio — Retrieved Passages]\n");
        for (idx, p) in atlas_passages.iter().enumerate() {
            user_msg.push_str(&format!("[{}] {}\n\n", idx + 1, p));
        }
    }
    if !web_block.is_empty() {
        user_msg.push_str(&web_block);
    }
    if !context_block.is_empty() {
        user_msg.push_str("Context:\n");
        user_msg.push_str(&context_block);
        user_msg.push_str("\n\n");
    }
    user_msg.push_str(&prompt);

    let formatted = format!(
        "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n",
        folio.system_prompt()
    );
    let is_grounded = explicit_folio
        .is_some_and(|f| matches!(f, OwlFolio::Encyclopedia | OwlFolio::Finance))
        || csv_guard.is_some()
        || atlas_retrieved
        || !context_block.is_empty();
    let temp = if is_grounded { 0.0 } else { 0.60 };

    let mut rx = engine
        .generate_stream(formatted, max_tokens, temp, 0.90)
        .await?;
    let auto_web_eligible = !atlas_passages.is_empty() && !force_web && context_block.is_empty();
    if auto_web_eligible {
        let mut initial = String::new();
        let mut streaming_live = false;
        while let Some(chunk) = rx.recv().await {
            if streaming_live {
                print!("{chunk}");
                let _ = std::io::Write::flush(&mut std::io::stdout());
                continue;
            }
            initial.push_str(&chunk);
            let lower = initial.to_ascii_lowercase();
            if initial.len() >= 48 && !lower.contains("not supported") {
                print!("{initial}");
                let _ = std::io::Write::flush(&mut std::io::stdout());
                streaming_live = true;
            }
        }
        if streaming_live {
            println!();
            return Ok(());
        }
        if initial
            .trim()
            .to_ascii_lowercase()
            .contains("not supported by passage")
        {
            if verbose {
                eprintln!(
                    "\x1b[1;36m[Owl Web Scout]\x1b[0m atlas-core passage did not answer -> searching web for: {prompt}"
                );
            }
            let web_out = crate::mink::execute_tool("web_search", &prompt).await;
            if !web_out.trim().is_empty() && !web_out.starts_with("web_search error") {
                let web_prompt = format!(
                    "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n[Owl Web Scout — Live Search Results]\n{web_out}\n\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
                    folio.system_prompt()
                );
                let mut web_rx = engine
                    .generate_stream(web_prompt, max_tokens, 0.0, 0.90)
                    .await?;
                while let Some(chunk) = web_rx.recv().await {
                    print!("{chunk}");
                    let _ = std::io::Write::flush(&mut std::io::stdout());
                }
                println!();
                return Ok(());
            }
        }
        println!("{initial}");
        return Ok(());
    }
    while let Some(chunk) = rx.recv().await {
        print!("{chunk}");
        let _ = std::io::Write::flush(&mut std::io::stdout());
    }
    println!();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_csv_guard_computes_exact_totals() {
        let csv = "Quarter,Revenue,COGS,OpEx | Q1,100M,40M,35M | Q2,120M,45M,38M | Q3,115M,50M,40M";
        let guard = compute_csv_guard(csv).expect("should parse csv");
        assert!(guard.contains("Revenue (n=3): sum=335.00, avg=111.67"));
        assert!(guard.contains("COGS (n=3): sum=135.00, avg=45.00"));
        assert!(guard.contains("OpEx (n=3): sum=113.00, avg=37.67"));
    }

    #[test]
    fn test_folio_flag_and_route_chapters() {
        assert_eq!(parse_folio_flag("kids"), Some(OwlFolio::Kids));
        assert_eq!(parse_folio_flag("analyst"), Some(OwlFolio::Analyst));
        assert_eq!(parse_folio_flag("romance"), Some(OwlFolio::Romance));
        assert_eq!(parse_route_and_chapters("kids 1"), (OwlFolio::Kids, 1));
        assert_eq!(parse_route_and_chapters("novel 10"), (OwlFolio::Novel, 10));
        assert_eq!(parse_route_and_chapters("kids 25"), (OwlFolio::Kids, 20));
        assert_eq!(
            parse_route_and_chapters("finance 5"),
            (OwlFolio::Finance, 1)
        );
        assert_eq!(
            parse_route_and_chapters("encyclopedia"),
            (OwlFolio::Encyclopedia, 1)
        );
        assert_eq!(
            strip_leading_chapter_heading("### Chapter 3: The First Star\nYuki looked up."),
            "Yuki looked up."
        );
        assert_eq!(
            trim_to_clean_chapter_end(
                "Echo stepped forward. The night was filled with\n### Chapter 3: Next\nMore text"
            ),
            "Echo stepped forward."
        );
        assert_eq!(
            extract_atlas_query_terms("Who built Angkor Wat?"),
            vec!["angkor".to_string(), "wat".to_string()]
        );
    }
}
