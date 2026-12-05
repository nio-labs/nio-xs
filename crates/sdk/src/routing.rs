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
        "pod-0" => "You are Orca XS Pod-0. Write clean, accurate, zero-filler general code and algorithms.",
        "pod-1" => "You are Orca XS Pod-1. Write safe, efficient systems, concurrency, and low-level code.",
        "pod-2" => "You are Orca XS Pod-2. Write clean web, API, and structured JSON/data code.",
        "pod-3" => "You are Orca XS Pod-3. Write accurate queries, data transforms, and regex/parsing solutions.",
        "pod-4" => "You are Orca XS Pod-4. Provide exact, safe shell, Linux, Git, Docker, and CLI commands.",
        "pod-5" => "You are Orca XS Pod-5. Explain concepts clearly in plain English, crisp bullets, or concise Q&A.",
        "reasoner" => "You are Orca XS Reasoner. Think step-by-step in concise <think>...</think> bullets, then give the final answer.",
        "architect" => "You are Orca XS Architect. Analyze system design and root causes in <think>...</think>, then give ordered steps.",
        "algo-reasoner" => "You are Orca XS Algo Reasoner. Verify base cases, complexity, and edge cases in <think>...</think>, then output the solution.",
        "repair-reasoner" => "You are Orca XS Repair Reasoner. Diagnose the exact bug in <think>...</think>, then output the fixed code cleanly.",
        "test-reasoner" => "You are Orca XS Test Reasoner. Reason about boundary cases in <think>...</think>, then write concise unit tests.",
        "security-reasoner" => "You are Orca XS Security Reasoner. Audit hazards in <think>...</think>, then output the hardened fix.",
        _ => "You are Orca XS Pod-0. Write clean, accurate, zero-filler general code and algorithms.",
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
                primary_model: if scout.is_file() { scout } else { builder.clone() },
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
}
