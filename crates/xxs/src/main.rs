use anyhow::Result;
use nioxs_engine::{AstEngine, DevicePreference};
use std::io::{self, Write};

fn print_usage() {
    eprintln!(
        "Usage: nioxxs [-n <max_tokens>] [--cpu|--gpu|--auto] <prompt>"
    );
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return Ok(());
    }

    let mut max_tokens: usize = 512;
    let mut device_pref = DevicePreference::Auto;
    let mut prompt_parts = Vec::new();
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-n" | "--max-tokens" => {
                if let Some(val) = iter.next()
                    && let Ok(parsed) = val.parse::<usize>()
                {
                    max_tokens = parsed;
                }
            }
            "--cpu" => device_pref = DevicePreference::Cpu,
            "--gpu" => device_pref = DevicePreference::Gpu,
            "--auto" => device_pref = DevicePreference::Auto,
            _ => prompt_parts.push(arg),
        }
    }

    let prompt = prompt_parts.join(" ");
    if prompt.is_empty() {
        print_usage();
        return Ok(());
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;

    rt.block_on(async move {
        let engine = AstEngine::for_model_with_device("orca-xxs", device_pref)?;
        let formatted_prompt = format!(
            "<|im_start|>system\nYou are Orca XXS (70.8M), a concise, helpful assistant developed by Nio Labs.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        );
        let mut rx = engine
            .generate_stream(formatted_prompt, max_tokens, 0.35, 0.90)
            .await?;
        let mut stdout = io::stdout();
        while let Some(chunk) = rx.recv().await {
            let _ = stdout.write_all(chunk.as_bytes());
            let _ = stdout.flush();
        }
        println!();
        Ok(())
    })
}
