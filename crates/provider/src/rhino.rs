//! Herd of Rhino & Rhino Pro CLI runner (`2×1.7B` default & `2×4B` `--max` parallel).

use crate::stream_flow::{FlowMode, StreamFlow};
use nioxs_engine::AstEngine;
use nioxs_sdk::routing::{
    parse_rhino_route, resolve_rhino_tokenizer, rhino_lead_system_prompt, rhino_role_gguf_name,
    system_prompt_for_rhino,
};
use std::path::PathBuf;

struct RhinoCliOpts {
    is_pro: bool,
    max_tier: bool,
    verify: bool,
    verbose: bool,
    explicit_role: Option<String>,
    max_tokens: usize,
    flow: FlowMode,
    prompt: String,
}

fn parse_args(is_pro: bool, raw_args: Vec<String>) -> Result<Option<RhinoCliOpts>, String> {
    if raw_args.is_empty() || raw_args.iter().any(|a| a == "-h" || a == "--help") {
        println!(
            "Usage: nioxs {} [--max] [--pro] [--verify] [--role <rhino-id>] [--flow <token|burst|paragraph>] [-n <max_tokens>] [-v|--verbose] <prompt>",
            if is_pro { "rhino-pro" } else { "rhino" }
        );
        return Ok(None);
    }

    let mut opts = RhinoCliOpts {
        is_pro,
        max_tier: false,
        verify: false,
        verbose: false,
        explicit_role: None,
        max_tokens: 2048,
        flow: FlowMode::Token,
        prompt: String::new(),
    };
    let mut parts = Vec::new();
    let mut it = raw_args.into_iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--pro" => opts.is_pro = true,
            "--max" => opts.max_tier = true,
            "--verify" => opts.verify = true,
            "--verbose" | "-v" => opts.verbose = true,
            "--role" => {
                opts.explicit_role = it.next();
            }
            "-n" | "--max-tokens" => {
                if let Some(v) = it.next() {
                    opts.max_tokens = v.parse::<usize>().unwrap_or(2048);
                }
            }
            "--flow" | "-f" => {
                if let Some(v) = it.next() {
                    opts.flow = match v.as_str() {
                        "burst" => FlowMode::Burst,
                        "paragraph" => FlowMode::Paragraph,
                        _ => FlowMode::Token,
                    };
                }
            }
            _ => parts.push(arg),
        }
    }
    opts.prompt = parts.join(" ").trim().to_string();
    if opts.prompt.is_empty() {
        return Err("Missing prompt for rhino".to_string());
    }
    Ok(Some(opts))
}

async fn run_single_turn(
    model_path: PathBuf,
    tokenizer_path: PathBuf,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: usize,
    temperature: f64,
) -> anyhow::Result<String> {
    let engine = AstEngine::from_paths(model_path, tokenizer_path);
    let formatted = format!(
        "<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
    );
    let mut rx = engine
        .generate_stream(formatted, max_tokens, temperature, 0.9)
        .await?;
    let mut out = String::new();
    while let Some(chunk) = rx.recv().await {
        out.push_str(&chunk);
    }
    Ok(out)
}

pub async fn run_rhino_cli(is_pro: bool, raw_args: Vec<String>) -> anyhow::Result<()> {
    let Some(opts) = parse_args(is_pro, raw_args).map_err(|e| anyhow::anyhow!(e))? else {
        return Ok(());
    };

    let models_dir = nioxs_artifacts::resolve_models_dir();
    let tokenizer_path = resolve_rhino_tokenizer(&models_dir);
    if !tokenizer_path.is_file() {
        anyhow::bail!(
            "Could not locate rhino-tokenizer.json in {}",
            models_dir.display()
        );
    }

    let lead_path = models_dir.join(rhino_role_gguf_name("rhino-lead", opts.max_tier, opts.is_pro));
    if !lead_path.is_file() {
        anyhow::bail!(
            "Missing Rhino Lead model: {} (place GGUFs in {})",
            lead_path.display(),
            models_dir.display()
        );
    }

    let target_role = if let Some(ref explicit) = opts.explicit_role {
        parse_rhino_route(explicit)
    } else {
        let route_raw = run_single_turn(
            lead_path.clone(),
            tokenizer_path.clone(),
            rhino_lead_system_prompt(),
            &opts.prompt,
            24,
            0.0,
        )
        .await
        .unwrap_or_else(|_| "rhino-think".to_string());
        parse_rhino_route(&route_raw)
    };

    let mut specialist_path =
        models_dir.join(rhino_role_gguf_name(target_role, opts.max_tier, opts.is_pro));
    let mut active_role = target_role;
    if !specialist_path.is_file() {
        let fallback_path =
            models_dir.join(rhino_role_gguf_name("rhino-think", opts.max_tier, opts.is_pro));
        if fallback_path.is_file() {
            specialist_path = fallback_path;
            active_role = "rhino-think";
        } else {
            specialist_path = lead_path.clone();
            active_role = "rhino-lead";
        }
    }

    if opts.verbose {
        let tier_label = if opts.max_tier { "4B --max" } else { "1.7B" };
        let mode_label = if opts.is_pro { "Rhino Pro" } else { "Rhino" };
        eprintln!(
            "\x1b[1;36m[{mode_label} {tier_label}]\x1b[0m parallel pair: rhino-lead + {active_role}"
        );
    }

    // 2× Parallel Herd execution: rhino-lead + specialist/thinking Rhino simultaneously.
    let lead_fut = run_single_turn(
        lead_path.clone(),
        tokenizer_path.clone(),
        system_prompt_for_rhino("rhino-lead"),
        &opts.prompt,
        256,
        0.2,
    );
    let spec_fut = run_single_turn(
        specialist_path,
        tokenizer_path.clone(),
        system_prompt_for_rhino(active_role),
        &opts.prompt,
        opts.max_tokens,
        0.2,
    );
    let (lead_res, spec_res) = tokio::join!(lead_fut, spec_fut);
    let mut final_text = spec_res.or(lead_res)?;

    if opts.verify {
        let fix_path =
            models_dir.join(rhino_role_gguf_name("rhino-fix", opts.max_tier, opts.is_pro));
        if fix_path.is_file() {
            if opts.verbose {
                eprintln!("\x1b[1;36m[Rhino --verify]\x1b[0m checking draft with rhino-fix...");
            }
            let verify_prompt = format!(
                "Verify and fix any bugs, edge cases, or formatting issues in this answer for the request.\n\nRequest: {}\n\nDraft:\n{}",
                opts.prompt, final_text
            );
            if let Ok(fixed) = run_single_turn(
                fix_path,
                tokenizer_path,
                system_prompt_for_rhino("rhino-fix"),
                &verify_prompt,
                opts.max_tokens,
                0.0,
            )
            .await
            {
                if !fixed.trim().is_empty() {
                    final_text = fixed;
                }
            }
        }
    }

    let mut flow = StreamFlow::new(opts.flow);
    flow.push(&final_text);
    flow.finish();
    println!();
    Ok(())
}
