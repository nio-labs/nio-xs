//! Episodic memory (`mink_memory.jsonl`) and replay buffer (`mink_replay.jsonl`)
//! shared across `nioxs-sdk`, `nioxs-ffi`, and `nioxs-provider`.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct MinkMemory {
    pub id: u64,
    pub scope: String,
    pub trigger: String,
    pub content: String,
    pub source: String,
    pub verified: bool,
    pub created_at: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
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

pub fn unix_now() -> u64 {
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

pub const WEB_MEMORY_TTL_SECS: u64 = 24 * 60 * 60;

pub fn is_memory_fresh(m: &MinkMemory, now: u64) -> bool {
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

pub fn looks_like_code_task(_prompt: &str, response: &str) -> bool {
    response.contains("```") || response.contains("def ") || response.contains("fn ")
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_roundtrip_and_retrieval() {
        let dir = std::env::temp_dir().join(format!("nioxs_sdk_mem_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("mink_memory.jsonl");

        let m1 = append_memory(&path, "global", "favorite editor", "Neovim", "teach", true)
            .expect("append m1");
        assert_eq!(m1.id, 1);

        let hits = retrieve_memories(&path, "what is my favorite editor", 3);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].content, "Neovim");

        let removed = forget_memories(&path, "1").expect("forget");
        assert_eq!(removed, 1);
        assert!(load_memories(&path).is_empty());

        let _ = fs::remove_dir_all(&dir);
    }
}
