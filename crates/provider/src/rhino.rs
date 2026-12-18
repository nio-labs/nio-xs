//! Herd of Rhino & Rhino Pro CLI runner (`2×1.7B` default & `2×4B` `--max` parallel).

use crate::stream_flow::{FlowMode, StreamFlow};
use nioxs_engine::{AstEngine, DevicePreference};
use nioxs_sdk::routing::{
    parse_rhino_route, resolve_rhino_tokenizer, rhino_fleet_stems, rhino_lead_system_prompt,
    rhino_role_gguf_name, system_prompt_for_rhino,
};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ThoughtMode {
    #[default]
    Low,
    Medium,
    High,
    Off,
}

struct RhinoCliOpts {
    is_pro: bool,
    flash_tier: bool,
    max_tier: bool,
    verify: bool,
    verbose: bool,
    explicit_role: Option<String>,
    max_tokens: Option<usize>,
    thought_mode: ThoughtMode,
    thought_budget: Option<i32>,
    flow: FlowMode,
    device_pref: DevicePreference,
    prompt: String,
}

fn parse_args(is_pro: bool, raw_args: Vec<String>) -> Result<Option<RhinoCliOpts>, String> {
    if raw_args.is_empty() || raw_args.iter().any(|a| a == "-h" || a == "--help") {
        println!(
            "Usage: nioxs {} [--flash] [--max] [--pro] [--verify] [--device <auto|cpu|gpu>] [--gpu] [--cpu] [--auto] [--low-thought|--medium-thought|--high-thought|--no-thought] [--max-thought-tokens <N>] [--role <rhino-id>] [--flow <token|burst|paragraph>] [-n <max_tokens>] [-v|--verbose] <prompt>",
            if is_pro { "rhino-pro" } else { "rhino" }
        );
        return Ok(None);
    }

    let mut opts = RhinoCliOpts {
        is_pro,
        flash_tier: false,
        max_tier: false,
        verify: false,
        verbose: false,
        explicit_role: None,
        max_tokens: None,
        thought_mode: ThoughtMode::Low,
        thought_budget: None,
        flow: FlowMode::Token,
        device_pref: DevicePreference::Auto,
        prompt: String::new(),
    };
    let mut parts = Vec::new();
    let mut it = raw_args.into_iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--pro" => opts.is_pro = true,
            "--flash" => {
                opts.flash_tier = true;
                opts.max_tier = false;
            }
            "--max" => {
                opts.max_tier = true;
                opts.flash_tier = false;
            }
            "--verify" => opts.verify = true,
            "--verbose" | "-v" => opts.verbose = true,
            "--low-thought" | "--less-thought" | "--low" => opts.thought_mode = ThoughtMode::Low,
            "--medium-thought" | "--medium" => opts.thought_mode = ThoughtMode::Medium,
            "--high-thought" | "--max-thought" | "--think" | "--high" => {
                opts.thought_mode = ThoughtMode::High
            }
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
                    opts.max_tokens = Some(v.parse::<usize>().unwrap_or(1024));
                }
            }
            "--device" => {
                if let Some(v) = it.next() {
                    opts.device_pref = DevicePreference::parse(&v);
                }
            }
            "--gpu" => opts.device_pref = DevicePreference::Gpu,
            "--cpu" => opts.device_pref = DevicePreference::Cpu,
            "--auto" => opts.device_pref = DevicePreference::Auto,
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

fn build_rhino_engine(
    model_path: PathBuf,
    tokenizer_path: PathBuf,
    device_pref: DevicePreference,
) -> AstEngine {
    let mut engine = AstEngine::from_paths(model_path, tokenizer_path);
    engine.set_device_preference(device_pref);
    engine
}

async fn run_single_turn_streaming(
    model_path: PathBuf,
    tokenizer_path: PathBuf,
    device_pref: DevicePreference,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: usize,
    temperature: f64,
    flow_mode: FlowMode,
    hide_think: bool,
) -> anyhow::Result<String> {
    let engine = build_rhino_engine(model_path, tokenizer_path, device_pref);
    let formatted = format!(
        "<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
    );
    let mut rx = engine
        .generate_stream_with_policy(
            formatted,
            max_tokens,
            temperature,
            0.9,
            Some(1.15),
            Some(256),
            None,
        )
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
            if "<think>".starts_with(trimmed) && trimmed.len() < "<think>".len() {
                continue;
            }
            if let Some(after_open) = trimmed.strip_prefix("<think>") {
                if let Some(close_idx) = after_open.find("</think>") {
                    if after_open[..close_idx].trim().is_empty() {
                        let rest = after_open[close_idx + "</think>".len()..].to_string();
                        first_buf = rest;
                        continue;
                    }
                } else if after_open.trim().is_empty()
                    || "</think>".starts_with(after_open.trim_start())
                {
                    continue;
                }
            }
            checked_first = true;
            if !trimmed.starts_with("<|begin_of_thought|>") && !trimmed.starts_with("<think>") {
                out.push_str("<|begin_of_thought|>\n");
                flow.push("<|begin_of_thought|>\n");
            }
            out.push_str(&first_buf);
            flow.push(&first_buf);
            first_buf.clear();
            continue;
        }
        out.push_str(&chunk);
        // Stop cleanly once <|end_of_solution|> is reached, a second <|begin_of_thought|> loop starts,
        // or the post-thought answer begins repeating a previous long line verbatim.
        if out.contains("<|end_of_solution|>")
            || out.contains("</|end_of_solution|>")
            || out.contains("<|ending_of_solution|>")
            || out.contains("</|ending_of_solution|>")
            || out.contains("</solution>")
            || (out.matches("<|begin_of_thought|>").count() >= 2 && has_answer_after_thought(&out))
        {
            flow.push(&chunk);
            break;
        }
        if chunk.contains('\n') && has_repeated_post_thought_line(&out) {
            break;
        }
        flow.push(&chunk);
    }
    if !first_buf.is_empty() {
        out.push_str(&first_buf);
        flow.push(&first_buf);
    }
    flow.finish();
    if !has_answer_after_thought(&out) {
        return Ok(String::new());
    }
    Ok(out)
}

fn has_answer_after_thought(out: &str) -> bool {
    let tail = out
        .rsplit_once("</think>")
        .or_else(|| out.rsplit_once("<|end_of_thought|>"))
        .map(|(_, after)| after)
        .unwrap_or(out);
    let stripped = tail
        .replace("<|begin_of_thought|>", "")
        .replace("<|end_of_thought|>", "")
        .replace("<think>", "")
        .replace("</think>", "");
    !stripped.trim().is_empty()
}

fn has_repeated_post_thought_line(out: &str) -> bool {
    let Some((_, after)) = out
        .rsplit_once("</think>")
        .or_else(|| out.rsplit_once("<|end_of_thought|>"))
    else {
        return false;
    };
    let mut seen = std::collections::HashSet::new();
    for line in after.lines() {
        let trimmed = line.trim();
        if trimmed.len() >= 40 && !seen.insert(trimmed) {
            return true;
        }
    }
    false
}

async fn run_single_turn(
    model_path: PathBuf,
    tokenizer_path: PathBuf,
    device_pref: DevicePreference,
    system_prompt: &str,
    user_prompt: &str,
    assistant_prefill: &str,
    max_tokens: usize,
    temperature: f64,
    suppressed_tokens: Option<Vec<u32>>,
) -> anyhow::Result<String> {
    let engine = build_rhino_engine(model_path, tokenizer_path, device_pref);
    let formatted = format!(
        "<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n{assistant_prefill}"
    );
    let mut rx = engine
        .generate_stream_with_policy(
            formatted,
            max_tokens,
            temperature,
            0.9,
            Some(1.15),
            Some(256),
            suppressed_tokens,
        )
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
    let fleet_name: &str = match (opts.is_pro, opts.max_tier, opts.flash_tier) {
        (false, false, true) => "Rhino Flash fleet",
        (true, false, true) => "Rhino Pro Flash fleet",
        (false, false, false) => "Rhino fleet",
        (true, false, false) => "Rhino Pro fleet",
        (false, true, _) => "Rhino Max fleet",
        (true, true, _) => "Rhino Pro Max fleet",
    };
    fleet_prefixes.extend(rhino_fleet_stems(
        opts.flash_tier,
        opts.max_tier,
        opts.is_pro,
    ));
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

    let lead_filename = if opts.flash_tier {
        "rhino-lead-0.6b-q4_k_m.gguf".to_string()
    } else {
        rhino_role_gguf_name("rhino-lead", opts.max_tier, opts.is_pro)
    };
    let lead_path = models_dir.join(&lead_filename);
    if !lead_path.is_file() {
        anyhow::bail!(
            "Missing Rhino Lead model: {} (place GGUFs in {})",
            lead_path.display(),
            models_dir.display()
        );
    }

    let mut routed_raw = None;
    let target_role = if let Some(ref explicit) = opts.explicit_role {
        parse_rhino_route(explicit)
    } else if matches!(
        opts.prompt.trim().to_ascii_lowercase().as_str(),
        "hi" | "hello" | "hey" | "yo" | "ping" | "test"
    ) {
        "rhino-lead"
    } else {
        let route_suffix = run_single_turn(
            lead_path.clone(),
            tokenizer_path.clone(),
            opts.device_pref,
            rhino_lead_system_prompt(),
            &opts.prompt,
            "<think>\n</think>\n\nrhino-",
            4,
            0.0,
            // Suppress <think>, </think>, and '<' so rhino-lead completes the specialist suffix in 1-2 tokens.
            Some(vec![151667, 151668, 27]),
        )
        .await
        .unwrap_or_else(|_| "think".to_string());
        let combined = format!("rhino-{}", route_suffix.trim());
        let parsed = parse_rhino_route(&combined);
        routed_raw = Some(combined);
        parsed
    };

    let mut specialist_path = models_dir.join(rhino_role_gguf_name(
        target_role,
        opts.max_tier,
        opts.is_pro,
    ));
    let mut active_role = target_role;
    if !specialist_path.is_file() {
        let fallback_path = models_dir.join(rhino_role_gguf_name(
            "rhino-think",
            opts.max_tier,
            opts.is_pro,
        ));
        if fallback_path.is_file() {
            specialist_path = fallback_path;
            active_role = "rhino-think";
        } else {
            specialist_path = lead_path.clone();
            active_role = "rhino-lead";
        }
    }

    if opts.verbose {
        let tier_label = if opts.max_tier {
            "4B --max"
        } else if opts.flash_tier {
            "0.6B+1.7B --flash"
        } else {
            "1.7B"
        };
        let mode_label = if opts.is_pro { "Rhino Pro" } else { "Rhino" };
        let route_note = routed_raw
            .as_deref()
            .map(|r| format!(" (routed={target_role}, raw={:?})", r.trim()))
            .unwrap_or_default();
        eprintln!(
            "\x1b[1;36m[{mode_label} {tier_label}]\x1b[0m parallel pair: rhino-lead + {active_role}{route_note}"
        );
    }

    // Only set LLAMA_ARG_THINK_BUDGET when explicitly requested via --max-thought-tokens
    // (setting LLAMA_ARG_REASONING=off causes Qwen3/OpenThoughts models to emit <|begin_of_thought|> / <|begin_of_solution|> loops).
    // SAFETY: called at CLI startup before spawning any worker threads for inference.
    unsafe {
        std::env::remove_var("LLAMA_ARG_REASONING");
        if let Some(budget) = opts.thought_budget {
            std::env::set_var("LLAMA_ARG_THINK_BUDGET", budget.to_string());
        } else {
            std::env::remove_var("LLAMA_ARG_THINK_BUDGET");
        }
    }

    let hide_think = opts.thought_mode == ThoughtMode::Off;
    let max_tokens = opts.max_tokens.unwrap_or(match opts.thought_mode {
        ThoughtMode::Low | ThoughtMode::Off => 1024,
        ThoughtMode::Medium => 2048,
        ThoughtMode::High => 4096,
    });
    let concise_suffix = match opts.thought_mode {
        ThoughtMode::Low | ThoughtMode::Off => {
            "\nKeep your <|begin_of_thought|>...<|end_of_thought|> brief (2-4 sentences). Then write ONLY the direct, concise final answer inside <|begin_of_solution|>...<|end_of_solution|>. Do not explain how you arrived at the answer, do not say 'let me break down', and do not mention 'the user'."
        }
        ThoughtMode::Medium => {
            "\nReason inside <|begin_of_thought|>...<|end_of_thought|>, then write ONLY the direct final answer inside <|begin_of_solution|>...<|end_of_solution|> without meta-commentary or repeating your thought steps."
        }
        ThoughtMode::High => {
            "\nReason inside <|begin_of_thought|>...<|end_of_thought|>, then write the direct final answer inside <|begin_of_solution|>...<|end_of_solution|>."
        }
    };

    if !opts.verify {
        let spec_prompt = format!("{}{concise_suffix}", system_prompt_for_rhino(active_role));
        let streamed = run_single_turn_streaming(
            specialist_path,
            tokenizer_path.clone(),
            opts.device_pref,
            &spec_prompt,
            &opts.prompt,
            max_tokens,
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
                    opts.device_pref,
                    &lead_prompt,
                    &opts.prompt,
                    256,
                    0.2,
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
        opts.device_pref,
        system_prompt_for_rhino("rhino-lead"),
        &opts.prompt,
        "",
        256,
        0.2,
        None,
    );
    let spec_fut = run_single_turn(
        specialist_path,
        tokenizer_path.clone(),
        opts.device_pref,
        system_prompt_for_rhino(active_role),
        &opts.prompt,
        "",
        max_tokens,
        0.2,
        None,
    );
    let (lead_res, spec_res) = tokio::join!(lead_fut, spec_fut);
    let mut final_text = spec_res.or(lead_res)?;

    let fix_path = models_dir.join(rhino_role_gguf_name(
        "rhino-fix",
        opts.max_tier,
        opts.is_pro,
    ));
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
            opts.device_pref,
            system_prompt_for_rhino("rhino-fix"),
            &verify_prompt,
            "",
            max_tokens,
            0.0,
            None,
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
