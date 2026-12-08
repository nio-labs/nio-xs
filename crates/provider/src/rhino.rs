//! Herd of Rhino & Rhino Pro CLI runner (`2×1.7B` default & `2×4B` `--max` parallel).

use crate::stream_flow::{FlowMode, StreamFlow};
use nioxs_engine::AstEngine;
use nioxs_sdk::routing::{
    parse_rhino_route, resolve_rhino_tokenizer, rhino_lead_system_prompt, rhino_role_gguf_name,
    system_prompt_for_rhino,
};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ThoughtMode {
    #[default]
    Less,
    Max,
    Off,
}

struct RhinoCliOpts {
    is_pro: bool,
    max_tier: bool,
    verify: bool,
    verbose: bool,
    explicit_role: Option<String>,
    max_tokens: usize,
    thought_mode: ThoughtMode,
    thought_budget: Option<i32>,
    flow: FlowMode,
    prompt: String,
}

fn parse_args(is_pro: bool, raw_args: Vec<String>) -> Result<Option<RhinoCliOpts>, String> {
    if raw_args.is_empty() || raw_args.iter().any(|a| a == "-h" || a == "--help") {
        println!(
            "Usage: nioxs {} [--max] [--pro] [--verify] [--less-thought|--max-thought|--no-thought] [--max-thought-tokens <N>] [--role <rhino-id>] [--flow <token|burst|paragraph>] [-n <max_tokens>] [-v|--verbose] <prompt>",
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
        max_tokens: 4096,
        thought_mode: ThoughtMode::Less,
        thought_budget: None,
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
            "--less-thought" => opts.thought_mode = ThoughtMode::Less,
            "--max-thought" | "--think" => opts.thought_mode = ThoughtMode::Max,
            "--no-thought" | "--no-think" => opts.thought_mode = ThoughtMode::Off,
            "--max-thought-tokens" => {
                if let Some(v) = it.next() {
                    if let Ok(n) = v.parse::<i32>() {
                        opts.thought_budget = Some(n);
                    }
                }
            }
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

async fn run_single_turn_streaming(
    model_path: PathBuf,
    tokenizer_path: PathBuf,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: usize,
    temperature: f64,
    flow_mode: FlowMode,
    hide_think: bool,
) -> anyhow::Result<String> {
    let engine = AstEngine::from_paths(model_path, tokenizer_path);
    let formatted = format!(
        "<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
    );
    let mut rx = engine
        .generate_stream(formatted, max_tokens, temperature, 0.9)
        .await?;
    let mut flow = StreamFlow::new(flow_mode);
    flow.set_show_think_tags(!hide_think);
    flow.set_hide_think(hide_think);
    let mut out = String::new();
    let mut first_buf = String::new();
    let mut checked_first = hide_think;
    while let Some(chunk) = rx.recv().await {
        if !checked_first {
            first_buf.push_str(&chunk);
            let trimmed = first_buf.trim_start();
            if trimmed.is_empty() {
                continue;
            }
            if "<|begin_of_thought|>".starts_with(trimmed)
                && trimmed.len() < "<|begin_of_thought|>".len()
            {
                continue;
            }
            checked_first = true;
            if !trimmed.starts_with("<|begin_of_thought|>") {
                out.push_str("<|begin_of_thought|>\n");
                flow.push("<|begin_of_thought|>\n");
            }
            out.push_str(&first_buf);
            flow.push(&first_buf);
            first_buf.clear();
            continue;
        }
        out.push_str(&chunk);
        // Stop immediately if the model tries to restart a second <|begin_of_thought|> loop.
        if out.matches("<|begin_of_thought|>").count() >= 2 {
            break;
        }
        flow.push(&chunk);
    }
    if !first_buf.is_empty() {
        out.push_str(&first_buf);
        flow.push(&first_buf);
    }
    flow.finish();
    Ok(out)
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

    let mut fleet_prefixes: Vec<String> = vec!["rhino-tokenizer".to_string()];
    let (fleet_name, base_pods): (&str, &[&str]) = match (opts.is_pro, opts.max_tier) {
        (false, false) => ("Rhino fleet", &["rhino-lead-1.7b", "rhino-think-1.7b"]),
        (true, false) => ("Rhino Pro fleet", &["rhino-lead-1.7b", "rhino-think-pro-1.7b"]),
        (false, true) => ("Rhino Max fleet", &["rhino-lead-4b", "rhino-think-4b"]),
        (true, true) => ("Rhino Pro Max fleet", &["rhino-lead-4b", "rhino-think-pro-4b"]),
    };
    fleet_prefixes.extend(base_pods.iter().map(|s| (*s).to_string()));
    if let Some(ref explicit) = opts.explicit_role {
        let role = parse_rhino_route(explicit);
        let role_stem = rhino_role_gguf_name(role, opts.max_tier, opts.is_pro)
            .trim_end_matches("-q4_k_m.gguf")
            .to_string();
        if !fleet_prefixes.contains(&role_stem) {
            fleet_prefixes.push(role_stem);
        }
    }
    let prefix_refs: Vec<&str> = fleet_prefixes.iter().map(String::as_str).collect();
    nioxs_artifacts::ensure_fleet_ready(fleet_name, &prefix_refs, None);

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
    } else if matches!(
        opts.prompt.trim().to_ascii_lowercase().as_str(),
        "hi" | "hello" | "hey" | "yo" | "ping" | "test"
    ) {
        "rhino-lead"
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

    // Keep llama-cli's built-in reasoning parser off so it doesn't swallow the
    // initial <|begin_of_thought|> token into `[Start thinking]`.
    // Only set LLAMA_ARG_THINK_BUDGET when explicitly requested via --max-thought-tokens
    // (setting a small budget with OpenThoughts models causes <|begin_of_thought|> to loop).
    // SAFETY: called at CLI startup before spawning any worker threads for inference.
    unsafe {
        std::env::set_var("LLAMA_ARG_REASONING", "off");
        if let Some(budget) = opts.thought_budget {
            std::env::set_var("LLAMA_ARG_THINK_BUDGET", budget.to_string());
        } else {
            std::env::remove_var("LLAMA_ARG_THINK_BUDGET");
        }
    }

    let hide_think = opts.thought_mode == ThoughtMode::Off;
    let concise_suffix = if opts.thought_mode == ThoughtMode::Max {
        ""
    } else {
        "\nReply directly and concisely to only what the user asked without inventing extra code or tasks."
    };

    if !opts.verify {
        let spec_prompt = format!("{}{concise_suffix}", system_prompt_for_rhino(active_role));
        let streamed = run_single_turn_streaming(
            specialist_path,
            tokenizer_path.clone(),
            &spec_prompt,
            &opts.prompt,
            opts.max_tokens,
            0.0,
            opts.flow,
            hide_think,
        )
        .await;
        match streamed {
            Ok(out) if !out.trim().is_empty() => {
                println!();
                return Ok(());
            }
            _ => {
                let lead_prompt =
                    format!("{}{concise_suffix}", system_prompt_for_rhino("rhino-lead"));
                run_single_turn_streaming(
                    lead_path,
                    tokenizer_path,
                    &lead_prompt,
                    &opts.prompt,
                    256,
                    0.0,
                    opts.flow,
                    hide_think,
                )
                .await?;
                println!();
                return Ok(());
            }
        }
    }

    // --verify mode: 2× Parallel Herd execution + rhino-fix pass before final output.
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

    let mut flow = StreamFlow::new(opts.flow);
    flow.push(&final_text);
    flow.finish();
    println!();
    Ok(())
}
