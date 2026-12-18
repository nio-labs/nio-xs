//! Model tier routing, pod selection, and LoRA/GGUF path resolution for
//! Orca, Mink, and Owl fleets.

use std::path::{Path, PathBuf};

pub const ORCA_XS_PODS: &[&str] = &[
    "pod-0",
    "pod-1",
    "pod-2",
    "pod-3",
    "pod-4",
    "pod-5",
    "reasoner",
    "architect",
    "algo-reasoner",
    "repair-reasoner",
    "test-reasoner",
    "security-reasoner",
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
    "pod-0"
}

pub fn lead_system_prompt() -> &'static str {
    "You are Orca XS Lead (135M). Reply with ONLY the single best pod id from: pod-0 (general coding and algorithms), pod-1 (systems, concurrency, and low-level implementation), pod-2 (web, APIs, and structured JSON/data), pod-3 (queries, transforms, and regex/parsing), pod-4 (shell, Linux, Git, Docker, and CLI operations), pod-5 (casual chat, greetings, plain-English docs, summaries, and general Q&A), reasoner (step-by-step <think> analysis and planning), architect (system design, component breakdown, and infra debugging), algo-reasoner (base cases, invariants, complexity, and math/logic verification), repair-reasoner (error-guided bug diagnosis and fixing broken code), test-reasoner (boundary cases and unit test generation), security-reasoner (hazard auditing and hardened fixes)."
}

pub fn system_prompt_for_pod(pod: &str) -> &'static str {
    match pod {
        "pod-0" => {
            "You are Orca XS Pod-0. Write clean, accurate, zero-filler general code and algorithms."
        }
        "pod-1" => {
            "You are Orca XS Pod-1. Write safe, efficient systems, concurrency, and low-level code."
        }
        "pod-2" => "You are Orca XS Pod-2. Write clean web, API, and structured JSON/data code.",
        "pod-3" => {
            "You are Orca XS Pod-3. Write accurate queries, data transforms, and regex/parsing solutions."
        }
        "pod-4" => {
            "You are Orca XS Pod-4. Provide exact, safe shell, Linux, Git, Docker, and CLI commands."
        }
        "pod-5" => {
            "You are Orca XS Pod-5. Explain concepts clearly in plain English, crisp bullets, or concise Q&A."
        }
        "reasoner" => {
            "You are Orca XS Reasoner. Think step-by-step in concise <think>...</think> bullets, then give the final answer."
        }
        "architect" => {
            "You are Orca XS Architect. Analyze system design and root causes in <think>...</think>, then give ordered steps."
        }
        "algo-reasoner" => {
            "You are Orca XS Algo Reasoner. Verify base cases, complexity, and edge cases in <think>...</think>, then output the solution."
        }
        "repair-reasoner" => {
            "You are Orca XS Repair Reasoner. Diagnose the exact bug in <think>...</think>, then output the fixed code cleanly."
        }
        "test-reasoner" => {
            "You are Orca XS Test Reasoner. Reason about boundary cases in <think>...</think>, then write concise unit tests."
        }
        "security-reasoner" => {
            "You are Orca XS Security Reasoner. Audit hazards in <think>...</think>, then output the hardened fix."
        }
        _ => {
            "You are Orca XS Pod-0. Write clean, accurate, zero-filler general code and algorithms."
        }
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

/// Resolved model & tokenizer paths for a given tier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TierPaths {
    pub tier_id: String,
    pub primary_model: PathBuf,
    pub secondary_model: Option<PathBuf>,
    pub tokenizer: PathBuf,
    pub lora_dir: Option<PathBuf>,
}

fn first_existing(candidates: &[PathBuf]) -> Option<PathBuf> {
    candidates.iter().find(|p| p.is_file()).cloned()
}

/// Resolves the primary/secondary GGUF and tokenizer paths for an SDK tier id
/// (`orca-xs`, `orca-nano`, `orca-mini`, `mink-xs`, `mink-s`, `mink`, `mink-pro`, `owl-xs`, `owl`).
pub const RHINO_HERD_ROLES: &[&str] = &[
    "rhino-code",
    "rhino-sys",
    "rhino-web",
    "rhino-sql",
    "rhino-cli",
    "rhino-qa",
    "rhino-think",
    "rhino-arch",
    "rhino-math",
    "rhino-fix",
    "rhino-test",
    "rhino-sec",
];

pub fn rhino_role_gguf_name(role_id: &str, max_tier: bool, is_pro: bool) -> String {
    let effective = if is_pro && matches!(role_id, "rhino-qa" | "rhino-think" | "rhino-sec") {
        format!("{role_id}-pro")
    } else {
        role_id.to_string()
    };
    let size_tag = if max_tier && matches!(role_id, "rhino-lead" | "rhino-think") {
        "4b"
    } else {
        "1.7b"
    };
    format!("{effective}-{size_tag}-q4_k_m.gguf")
}

/// Returns all GGUF model stems for a Rhino tier (`lead` + all 12 herd specialists).
/// Pro overrides (`-qa-pro`, `-think-pro`, `-sec-pro`) are included only when `is_pro` is true.
pub fn rhino_fleet_stems(flash_tier: bool, max_tier: bool, is_pro: bool) -> Vec<String> {
    let lead = if flash_tier {
        "rhino-lead-0.6b".to_string()
    } else {
        rhino_role_gguf_name("rhino-lead", max_tier, is_pro)
            .trim_end_matches("-q4_k_m.gguf")
            .to_string()
    };
    let mut stems = vec![lead];
    for role in RHINO_HERD_ROLES {
        let stem = rhino_role_gguf_name(role, max_tier, is_pro)
            .trim_end_matches("-q4_k_m.gguf")
            .to_string();
        if !stems.contains(&stem) {
            stems.push(stem);
        }
    }
    stems
}

pub fn parse_rhino_route(raw: &str) -> &'static str {
    let lower = raw.trim().to_ascii_lowercase();
    for token in lower.split(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '_') {
        if token.is_empty() {
            continue;
        }
        if token == "rhino-lead" || token == "lead" {
            return "rhino-lead";
        }
        for role in RHINO_HERD_ROLES {
            if token == *role || token == role.trim_start_matches("rhino-") {
                return role;
            }
        }
    }
    "rhino-think"
}

pub fn rhino_lead_system_prompt() -> &'static str {
    "You are Rhino Lead, a classifier that routes each user request to the single best specialist ID.\n\
Specialist IDs:\n\
- rhino-code: general coding, algorithms, Python/Java/Go/JS functions, data structures\n\
- rhino-sys: Rust, C, C++, systems programming, concurrency, memory\n\
- rhino-web: TypeScript, React/Vue, HTTP APIs, JSON schemas\n\
- rhino-sql: SQL queries, regex, parsing, data transforms\n\
- rhino-cli: Linux, Bash, Git, Docker, DevOps commands\n\
- rhino-qa: general knowledge Q&A, explanations, writing, summaries\n\
- rhino-think: multi-step logic, puzzles, planning, deep reasoning\n\
- rhino-arch: system architecture, distributed systems, infra debugging\n\
- rhino-math: math, proofs, equations, complexity bounds\n\
- rhino-fix: debugging errors, stack traces, fixing broken code\n\
- rhino-test: writing unit or integration tests\n\
- rhino-sec: security audits, vulnerabilities, exploit analysis, hardening\n\n\
Examples:\n\
User: write a python function to reverse a linked list\n\
Answer: rhino-code\n\
User: write a SQL query to find duplicate emails\n\
Answer: rhino-sql\n\
User: what is the capital of Spain?\n\
Answer: rhino-qa\n\
User: audit this JWT verification code for vulnerabilities\n\
Answer: rhino-sec\n\n\
Reply with ONLY the specialist suffix after rhino-."
}

pub fn system_prompt_for_rhino(role_id: &str) -> &'static str {
    match role_id {
        "rhino-lead" => {
            "You are Rhino Lead, the fast router and coordinator of the Herd of Rhino. Answer clearly and concisely."
        }
        "rhino-code" => {
            "You are Rhino Code. Write clean, correct, idiomatic code and algorithms with minimal filler."
        }
        "rhino-sys" => {
            "You are Rhino Sys. Deliver memory-safe, thread-safe Rust, C, C++, and systems code."
        }
        "rhino-web" => {
            "You are Rhino Web. Produce clean TypeScript, JavaScript, Python, API handlers, and valid JSON schemas."
        }
        "rhino-sql" => {
            "You are Rhino SQL. Write accurate SQL queries, regular expressions, and data transforms."
        }
        "rhino-cli" => {
            "You are Rhino CLI. Provide safe, accurate Linux, Bash, Git, Docker, and DevOps commands."
        }
        "rhino-qa" => {
            "You are Rhino QA. Give clear, accurate, well-structured answers, summaries, and writing."
        }
        "rhino-think" => {
            "You are Rhino Think. Reason step by step inside <think>...</think> before giving a concise, verified final answer."
        }
        "rhino-arch" => {
            "You are Rhino Arch. Break down system architecture, interfaces, failure modes, and trade-offs clearly."
        }
        "rhino-math" => {
            "You are Rhino Math. Derive invariants, proofs, edge cases, and complexity bounds inside <think>...</think> before answering."
        }
        "rhino-fix" => {
            "You are Rhino Fix. Diagnose root causes from errors or failing tests and emit minimal, verified patches."
        }
        "rhino-test" => {
            "You are Rhino Test. Generate thorough unit and integration tests covering edge and boundary cases."
        }
        "rhino-sec" => {
            "You are Rhino Sec. Perform thorough threat modeling, security auditing, and hardened remediation."
        }
        _ => {
            "You are Rhino Think. Reason step by step inside <think>...</think> before giving a concise, verified final answer."
        }
    }
}

pub fn resolve_rhino_tokenizer(models_dir: &Path) -> PathBuf {
    first_existing(&[
        models_dir.join("rhino-tokenizer.json"),
        models_dir.join("qwen3-tokenizer.json"),
        models_dir.join("orca-tokenizer.json"),
        models_dir.join("tokenizer.json"),
    ])
    .unwrap_or_else(|| models_dir.join("rhino-tokenizer.json"))
}

pub fn resolve_tier_paths(models_dir: &Path, tier: &str) -> Result<TierPaths, String> {
    let norm = tier.trim().to_ascii_lowercase();
    let tok_orca = first_existing(&[
        models_dir.join("orca-tokenizer.json"),
        models_dir.join("orca-xs-tokenizer.json"),
        models_dir.join("tokenizer.json"),
    ])
    .unwrap_or_else(|| models_dir.join("orca-tokenizer.json"));

    match norm.as_str() {
        "orca-xs" => {
            let xs_dir = resolve_orca_xs_dir(models_dir);
            let lead = xs_dir.join("orca-xs-lead-135m-q4_k_m.gguf");
            let tok = first_existing(&[
                xs_dir.join("orca-xs-tokenizer.json"),
                models_dir.join("orca-xs-tokenizer.json"),
                tok_orca.clone(),
            ])
            .unwrap_or(tok_orca);
            Ok(TierPaths {
                tier_id: "orca-xs".into(),
                primary_model: lead,
                secondary_model: Some(pod_gguf_path(&xs_dir, "pod-0")),
                tokenizer: tok,
                lora_dir: None,
            })
        }
        "orca-nano" => Ok(TierPaths {
            tier_id: "orca-nano".into(),
            primary_model: models_dir.join("orca-nano-lead-0.5b-q4_k_m.gguf"),
            secondary_model: Some(models_dir.join("orca-nano-pod-0-0.5b-q4_k_m.gguf")),
            tokenizer: tok_orca,
            lora_dir: None,
        }),
        "orca-mini" | "orca" => Ok(TierPaths {
            tier_id: "orca-mini".into(),
            primary_model: models_dir.join("orca-mini-lead-1.5b-q4_k_m.gguf"),
            secondary_model: Some(models_dir.join("orca-mini-pod-0-1.5b-q4_k_m.gguf")),
            tokenizer: tok_orca,
            lora_dir: None,
        }),
        "mink-xs" => Ok(TierPaths {
            tier_id: "mink-xs".into(),
            primary_model: models_dir.join("mink-xs-scout-135m-q4_k_m.gguf"),
            secondary_model: Some(models_dir.join("mink-xs-builder-135m-q4_k_m.gguf")),
            tokenizer: first_existing(&[
                models_dir.join("orca-xs-tokenizer.json"),
                tok_orca.clone(),
            ])
            .unwrap_or(tok_orca),
            lora_dir: Some(models_dir.join("mink_loras")),
        }),
        "mink-s" => Ok(TierPaths {
            tier_id: "mink-s".into(),
            primary_model: models_dir.join("mink-s-reflex-0.5b-iq3_xxs.gguf"),
            secondary_model: None,
            tokenizer: tok_orca,
            lora_dir: Some(models_dir.join("mink_loras")),
        }),
        "mink" | "mink-1.5b" => {
            let scout = models_dir.join("mink-scout-0.5b-q4_k_m.gguf");
            let builder = models_dir.join("mink-builder-1.5b-q4_k_m.gguf");
            Ok(TierPaths {
                tier_id: "mink-1.5b".into(),
                primary_model: if scout.is_file() {
                    scout
                } else {
                    builder.clone()
                },
                secondary_model: Some(builder),
                tokenizer: tok_orca,
                lora_dir: Some(models_dir.join("mink_loras")),
            })
        }
        "mink-pro" | "mink-pro-3b" => Ok(TierPaths {
            tier_id: "mink-pro-3b".into(),
            primary_model: models_dir.join("mink-pro-3b-q4_k_m.gguf"),
            secondary_model: None,
            tokenizer: tok_orca,
            lora_dir: Some(models_dir.join("mink_loras")),
        }),
        "owl-xs" => Ok(TierPaths {
            tier_id: "owl-xs".into(),
            primary_model: models_dir.join("owl-xs-135m-q4_k_m.gguf"),
            secondary_model: None,
            tokenizer: first_existing(&[
                models_dir.join("orca-xs-tokenizer.json"),
                tok_orca.clone(),
            ])
            .unwrap_or(tok_orca),
            lora_dir: None,
        }),
        "owl" => Ok(TierPaths {
            tier_id: "owl".into(),
            primary_model: models_dir.join("owl-0.5b-q4_k_m.gguf"),
            secondary_model: None,
            tokenizer: tok_orca,
            lora_dir: None,
        }),
        "rhino-flash" | "rhino-pro-flash" | "rhino" | "rhino-pro" | "rhino-max"
        | "rhino-pro-max" => {
            let flash_tier = matches!(norm.as_str(), "rhino-flash" | "rhino-pro-flash");
            let max_tier = matches!(norm.as_str(), "rhino-max" | "rhino-pro-max");
            let is_pro = matches!(
                norm.as_str(),
                "rhino-pro-flash" | "rhino-pro" | "rhino-pro-max"
            );
            let lead_name = if flash_tier {
                "rhino-lead-0.6b-q4_k_m.gguf".to_string()
            } else {
                rhino_role_gguf_name("rhino-lead", max_tier, is_pro)
            };
            Ok(TierPaths {
                tier_id: norm,
                primary_model: models_dir.join(lead_name),
                secondary_model: Some(models_dir.join(rhino_role_gguf_name(
                    "rhino-think",
                    max_tier,
                    is_pro,
                ))),
                tokenizer: resolve_rhino_tokenizer(models_dir),
                lora_dir: None,
            })
        }
        _ => Err(format!("Unknown model tier '{tier}'")),
    }
}

/// Resolves an optional LoRA name or path inside `models_dir/mink_loras` (or direct path).
pub fn resolve_lora_path(models_dir: &Path, lora: &str) -> Option<PathBuf> {
    let direct = PathBuf::from(lora);
    if direct.exists() {
        return Some(direct);
    }
    let loras_dir = models_dir.join("mink_loras");
    let candidates = [
        loras_dir.join(lora),
        loras_dir.join(format!("{lora}.gguf")),
        loras_dir.join(format!("{lora}.safetensors")),
        loras_dir.join(lora).join("adapter_model.safetensors"),
    ];
    candidates.into_iter().find(|p| p.exists())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_lead_route() {
        assert_eq!(parse_lead_route("pod-1"), "pod-1");
        assert_eq!(parse_lead_route("repair-reasoner"), "repair-reasoner");
        assert_eq!(parse_lead_route("Route: pod-4\n"), "pod-4");
        assert_eq!(parse_lead_route("good algorithm"), "pod-0");
        assert_eq!(parse_lead_route("unknown-pod"), "pod-0");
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

    #[test]
    fn test_rhino_routing_and_filenames() {
        assert_eq!(parse_rhino_route("rhino-code"), "rhino-code");
        assert_eq!(parse_rhino_route("Route: sys\n"), "rhino-sys");
        assert_eq!(parse_rhino_route("unknown"), "rhino-think");
        assert_eq!(
            rhino_role_gguf_name("rhino-sec", false, true),
            "rhino-sec-pro-1.7b-q4_k_m.gguf"
        );
        assert_eq!(
            rhino_role_gguf_name("rhino-lead", true, false),
            "rhino-lead-4b-q4_k_m.gguf"
        );
        assert_eq!(
            rhino_role_gguf_name("rhino-think", true, true),
            "rhino-think-pro-4b-q4_k_m.gguf"
        );
        assert_eq!(
            rhino_role_gguf_name("rhino-code", true, true),
            "rhino-code-1.7b-q4_k_m.gguf"
        );
        let base_stems = rhino_fleet_stems(false, false, false);
        assert!(!base_stems.iter().any(|s| s.contains("-pro")));
        let pro_stems = rhino_fleet_stems(false, false, true);
        assert_eq!(pro_stems.iter().filter(|s| s.contains("-pro")).count(), 3);
    }
}
