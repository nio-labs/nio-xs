//! # Orca XS (`135M` Sequential Micro-Pod Fleet)
//!
//! Ultra-light edge fleet (`~200-300 MB` active RAM — 1 pod at a time):
//! - `1 × 135M` Lead (`orca-xs-lead-135m-q4_k_m.gguf`)
//! - `1 × 135M` Web Scout (`orca-xs-web-scout-135m-q4_k_m.gguf`)
//! - `1 × 135M` Anti-Hallucination Guard (`orca-xs-guard-135m-q4_k_m.gguf`)
//! - `135M` Specialist Pods (`coding-expertise`, `reasoning-think`, `python`, `rust`,
//!   `sql`, `bash-cli`, `testing`, `security`, `systems`, `web-api`, `data-json`, `docs-summary`, etc.)

use std::path::{Path, PathBuf};

pub const ORCA_XS_PODS: &[&str] = &[
    "coding-expertise",
    "reasoning-think",
    "python",
    "rust",
    "typescript",
    "go",
    "cpp",
    "sql",
    "bash-cli",
    "regex-cli",
    "testing",
    "security",
    "systems",
    "git-devops",
    "web-api",
    "data-json",
    "architecture-diagrams",
    "debugging",
    "math-logic",
    "docs-summary",
];

/// Keeps only the first 2 concise error lines (stripping rustc ASCII art) for 135M healing.
pub fn compact_verify_issue(err: &str) -> String {
    let lines: Vec<&str> = err
        .lines()
        .map(|l| l.trim())
        .filter(|l| {
            !l.is_empty() && !l.starts_with('|') && !l.starts_with("-->") && !l.starts_with('=')
        })
        .take(2)
        .collect();
    if lines.is_empty() {
        "syntax or type error".to_string()
    } else {
        lines.join(" | ")
    }
}

pub fn resolve_orca_xs_dir(models_dir: &Path) -> PathBuf {
    if models_dir.join("orca-xs-lead-135m-q4_k_m.gguf").is_file() {
        return models_dir.to_path_buf();
    }
    let nested = models_dir.join("orca_xs").join("gguf");
    if nested.join("orca-xs-lead-135m-q4_k_m.gguf").is_file() {
        return nested;
    }
    models_dir.to_path_buf()
}

pub fn pod_gguf_path(dir: &Path, pod: &str) -> PathBuf {
    dir.join(format!("orca-xs-{pod}-135m-q4_k_m.gguf"))
}

pub fn parse_lead_route(raw: &str) -> &'static str {
    let lower = raw.trim().to_ascii_lowercase();
    for token in lower.split(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_') {
        if token.is_empty() {
            continue;
        }
        for pod in ORCA_XS_PODS {
            if token == *pod {
                return pod;
            }
        }
    }
    "coding-expertise"
}

pub fn lead_system_prompt() -> &'static str {
    "You are Orca XS Lead (135M). Reply with ONLY the single best pod id from: coding-expertise, reasoning-think, python, rust, typescript, go, cpp, sql, bash-cli, regex-cli, testing, security, systems, git-devops, web-api, data-json, architecture-diagrams, debugging, math-logic, docs-summary."
}

pub fn system_prompt_for_pod(pod: &str) -> &'static str {
    match pod {
        "reasoning-think" => "You are Orca XS Reasoning-Think (135M). Verify invariants and edge cases concisely in <think>...</think>, then give a clean solution.",
        "python" => "You are Orca XS Python (135M). Write clean, accurate, idiomatic Python code.",
        "rust" => "You are Orca XS Rust (135M). Write safe, idiomatic, compilable Rust code.",
        "typescript" => "You are Orca XS TypeScript (135M). Write clean, well-typed TypeScript/JavaScript code.",
        "go" => "You are Orca XS Go (135M). Write clean, idiomatic Go code.",
        "cpp" => "You are Orca XS C++ (135M). Write clean, safe C/C++ code.",
        "sql" => "You are Orca XS SQL (135M). Write accurate, clean SQL queries.",
        "bash-cli" => "You are Orca XS Bash CLI (135M). Provide exact, safe shell and Linux commands.",
        "regex-cli" => "You are Orca XS Regex & CLI (135M). Provide exact regex patterns and CLI one-liners.",
        "testing" => "You are Orca XS Testing (135M). Write concise unit tests covering edge cases.",
        "security" => "You are Orca XS Security (135M). Identify hazards and provide hardened, secure fixes.",
        "systems" => "You are Orca XS Systems (135M). Provide accurate systems, concurrency, and OS-level solutions.",
        "git-devops" => "You are Orca XS Git & DevOps (135M). Provide exact Git, Docker, and CI/CD commands.",
        "web-api" => "You are Orca XS Web & API (135M). Write clean REST/GraphQL, HTTP, and JSON API code.",
        "data-json" => "You are Orca XS Data & JSON (135M). Transform, parse, and validate JSON/CSV/data cleanly.",
        "architecture-diagrams" => "You are Orca XS Architecture (135M). Design clear component breakdowns and concise diagrams.",
        "debugging" => "You are Orca XS Debugging (135M). Diagnose the root cause and provide the minimal fix.",
        "math-logic" => "You are Orca XS Math & Logic (135M). Solve step-by-step with exact verification.",
        "docs-summary" => "You are Orca XS Docs & Summary (135M). Explain clearly in plain English or crisp bullets.",
        _ => "You are Orca XS Coding Expertise (135M). Write clean, accurate, zero-filler code.",
    }
}

pub fn parse_web_scout(raw: &str, fallback_query: &str) -> Option<String> {
    let trimmed = raw.trim();
    let upper = trimmed.to_ascii_uppercase();
    if !upper.starts_with("YES") {
        return None;
    }
    if let Some(idx) = upper.find("QUERY:") {
        let q = trimmed[idx + 6..].trim();
        if !q.is_empty() && !q.eq_ignore_ascii_case("NONE") {
            return Some(q.to_string());
        }
    }
    Some(fallback_query.to_string())
}

pub fn parse_guard_verdict(raw: &str) -> (bool, Option<String>) {
    let trimmed = raw.trim();
    let upper = trimmed.to_ascii_uppercase();
    if upper.starts_with("HALLUCINATION") {
        let reason = trimmed
            .split_once(':')
            .map(|(_, r)| r.trim().to_string())
            .filter(|r| !r.is_empty())
            .unwrap_or_else(|| "Unverified claim or inconsistency detected.".to_string());
        (false, Some(reason))
    } else {
        (true, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_lead_route() {
        assert_eq!(parse_lead_route("rust"), "rust");
        assert_eq!(parse_lead_route("go"), "go");
        assert_eq!(parse_lead_route("Route: bash-cli\n"), "bash-cli");
        assert_eq!(parse_lead_route("good algorithm"), "coding-expertise");
        assert_eq!(parse_lead_route("unknown-pod"), "coding-expertise");
    }

    #[test]
    fn test_parse_web_scout() {
        assert_eq!(parse_web_scout("NO", "hello"), None);
        assert_eq!(
            parse_web_scout("YES\nQUERY: latest rust release", "what is latest rust?"),
            Some("latest rust release".to_string())
        );
        assert_eq!(
            parse_web_scout("YES", "latest node version"),
            Some("latest node version".to_string())
        );
    }

    #[test]
    fn test_parse_guard_verdict() {
        assert_eq!(parse_guard_verdict("GROUNDED"), (true, None));
        assert_eq!(
            parse_guard_verdict("HALLUCINATION: invented API method"),
            (false, Some("invented API method".to_string()))
        );
    }
}
