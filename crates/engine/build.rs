use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_zig_kernels)");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let zig_dir = manifest_dir.join("../engine-zig");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    println!(
        "cargo:rerun-if-changed={}",
        zig_dir.join("build.zig").display()
    );
    for file in ["c_api.zig", "quant.zig", "gguf.zig", "mmap_streamer.zig"] {
        println!(
            "cargo:rerun-if-changed={}",
            zig_dir.join("src").join(file).display()
        );
    }

    let zig_ok = Command::new("zig")
        .arg("version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !zig_ok {
        println!(
            "cargo:warning=zig compiler not found; building nioxs-engine without Zig SIMD kernels"
        );
        return;
    }

    let zig_prefix = out_dir.join("zig-out");
    let zig_cache = out_dir.join("zig-cache");
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let cpu_flag = match target_arch.as_str() {
        "x86_64" => "-Dcpu=x86_64_v3",
        "aarch64" => "-Dcpu=baseline",
        _ => "-Dcpu=baseline",
    };

    let status = Command::new("zig")
        .current_dir(&zig_dir)
        .args([
            "build",
            "lib",
            "-Doptimize=ReleaseFast",
            cpu_flag,
            "--prefix",
            zig_prefix.to_str().unwrap(),
            "--cache-dir",
            zig_cache.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke zig build");

    if !status.success() {
        panic!("zig build lib failed with status {status}");
    }

    println!("cargo:rustc-cfg=has_zig_kernels");
    println!(
        "cargo:rustc-link-search=native={}",
        zig_prefix.join("lib").display()
    );
    println!("cargo:rustc-link-lib=static=nioxs_core");
}
