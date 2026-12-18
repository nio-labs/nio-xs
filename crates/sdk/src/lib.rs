//! # `nioxs-sdk` — Unified Native Rust SDK for Orca, Mink, and Owl
//!
//! Exposes the 6 core primitives shared across CLI (`nioxs-provider`),
//! Tauri 2.0 (`#[tauri::command]`), and Flutter/Mobile (`nioxs-ffi`):
//! 1. `NioSdk::init(models_dir, device_pref)`
//! 2. `NioSdk::catalog()`
//! 3. `NioSdk::pull(id, on_progress)`
//! 4. `NioSdk::load(tier, lora)` / `NioSdk::unload()`
//! 5. `NioSdk::generate_stream(prompt, opts, on_token)`
//! 6. `NioSdk::teach(trigger, fact)` / `NioSdk::memories()`

pub mod catalog;
pub mod memory;
pub mod routing;

use anyhow::{Context, Result, anyhow};
use catalog::{CatalogEntry, build_catalog};
use memory::{
    MinkMemory, append_memory, extract_natural_teaching, load_memories, retrieve_memories,
};
use nioxs_artifacts::{
    ProgressListener, default_manifest, download_and_verify_model, is_model_ready,
};
use nioxs_engine::{AstEngine, DevicePreference};
use routing::{
    TierPaths, compact_verify_issue, lead_system_prompt, parse_lead_route, parse_rhino_route,
    pod_gguf_path, resolve_lora_path, resolve_orca_xs_dir, resolve_tier_paths,
    rhino_lead_system_prompt, rhino_role_gguf_name, system_prompt_for_pod, system_prompt_for_rhino,
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Hardware execution preference exposed by the SDK.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DevicePref {
    #[default]
    Auto,
    Gpu,
    Cpu,
}

impl From<DevicePref> for DevicePreference {
    fn from(value: DevicePref) -> Self {
        match value {
            DevicePref::Auto => DevicePreference::Auto,
            DevicePref::Gpu => DevicePreference::Gpu,
            DevicePref::Cpu => DevicePreference::Cpu,
        }
    }
}

/// Progress update emitted during `NioSdk::pull`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PullProgress {
    pub artifact_id: String,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
}

/// Result summary returned after `NioSdk::pull`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PullResult {
    pub id: String,
    pub downloaded_artifacts: Vec<String>,
    pub models_dir: PathBuf,
}

/// Metadata for the currently loaded tier/model and optional LoRA adapter.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoadedModel {
    pub tier_id: String,
    pub primary_model: PathBuf,
    pub secondary_model: Option<PathBuf>,
    pub tokenizer: PathBuf,
    pub lora_path: Option<PathBuf>,
    pub lora_fallback_reason: Option<String>,
}

/// Options controlling `NioSdk::generate_stream`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GenerateOpts {
    pub max_tokens: usize,
    pub temperature: f64,
    pub top_p: f64,
    pub verify: bool,
    pub use_memory: bool,
    pub lora: Option<String>,
}

impl Default for GenerateOpts {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            temperature: 0.2,
            top_p: 0.9,
            verify: false,
            use_memory: true,
            lora: None,
        }
    }
}

/// Summary returned when `generate_stream` completes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GenerateSummary {
    pub tier_id: String,
    pub routed_pod: Option<String>,
    pub used_lora: Option<PathBuf>,
    pub lora_fell_back_to_base: bool,
    pub healed: bool,
    pub text: String,
}

/// Optional verification hook for `--verify` healing (e.g. `rustc`/`python3` on desktop CLI,
/// or a sandboxed/no-op verifier on mobile/web).
pub trait VerifyHook: Send + Sync {
    fn verify(&self, response: &str) -> std::result::Result<(), String>;
}

struct CallbackProgress<F: Fn(PullProgress) + Send + Sync> {
    artifact_id: String,
    cb: F,
}

impl<F: Fn(PullProgress) + Send + Sync> ProgressListener for CallbackProgress<F> {
    fn on_start(&self, _name: &str, total: u64) {
        (self.cb)(PullProgress {
            artifact_id: self.artifact_id.clone(),
            downloaded_bytes: 0,
            total_bytes: total,
        });
    }

    fn on_chunk(&self, downloaded: u64, total: u64) {
        (self.cb)(PullProgress {
            artifact_id: self.artifact_id.clone(),
            downloaded_bytes: downloaded,
            total_bytes: total,
        });
    }

    fn on_verify(&self, _name: &str) {}

    fn on_complete(&self, _path: &Path) {}
}

/// Primary SDK handle for Orca, Mink, and Owl inference, model management, and memory.
pub struct NioSdk {
    models_dir: PathBuf,
    memory_file: PathBuf,
    device_pref: DevicePref,
    loaded: Option<LoadedModel>,
    verify_hook: Option<Arc<dyn VerifyHook>>,
}

impl NioSdk {
    /// Primitive 1: Configure storage path and hardware device preference (`auto` / `gpu` / `cpu`).
    pub fn init(models_dir: PathBuf, device_pref: DevicePref) -> Result<Self> {
        std::fs::create_dir_all(&models_dir)
            .with_context(|| format!("Failed to create models_dir {}", models_dir.display()))?;
        let memory_file = models_dir.join("mink_memory.jsonl");
        Ok(Self {
            models_dir,
            memory_file,
            device_pref,
            loaded: None,
            verify_hook: None,
        })
    }

    /// Overrides the episodic memory file path (e.g. `~/.nioxs/mink_memory.jsonl` for CLI parity).
    pub fn set_memory_file(&mut self, path: PathBuf) {
        self.memory_file = path;
    }

    /// Attaches an optional code/output verifier for `--verify` healing loops.
    pub fn set_verify_hook(&mut self, hook: Arc<dyn VerifyHook>) {
        self.verify_hook = Some(hook);
    }

    pub fn models_dir(&self) -> &Path {
        &self.models_dir
    }

    pub fn device_pref(&self) -> DevicePref {
        self.device_pref
    }

    pub fn loaded(&self) -> Option<&LoadedModel> {
        self.loaded.as_ref()
    }

    /// Primitive 2: List available Orca, Mink, Owl tiers & LoRAs with sizes, RAM, and install status.
    pub fn catalog(&self) -> Vec<CatalogEntry> {
        build_catalog(&self.models_dir)
    }

    /// Primitive 3: Download model/LoRA artifacts on demand with SHA-256 verification and progress.
    pub async fn pull<F>(&self, id: &str, on_progress: F) -> Result<PullResult>
    where
        F: Fn(PullProgress) + Send + Sync + Clone + 'static,
    {
        let catalog = self.catalog();
        let norm = id.trim().to_ascii_lowercase();
        let entry = catalog
            .iter()
            .find(|c| c.id == norm)
            .ok_or_else(|| anyhow!("Unknown catalog id '{id}'"))?;

        let manifest = default_manifest();
        let matching: Vec<_> = manifest
            .into_iter()
            .filter(|m| {
                entry
                    .artifact_prefixes
                    .iter()
                    .any(|p| m.model_id.starts_with(p) || m.model_id == *p)
            })
            .collect();

        if matching.is_empty() {
            return Err(anyhow!(
                "No downloadable manifest artifacts registered yet for '{id}'"
            ));
        }

        let client = reqwest::Client::new();
        let mut downloaded_artifacts = Vec::new();
        for artifact in matching {
            if is_model_ready(&artifact.model_id, Some(&self.models_dir)) {
                downloaded_artifacts.push(artifact.model_id);
                continue;
            }
            let listener = CallbackProgress {
                artifact_id: artifact.model_id.clone(),
                cb: on_progress.clone(),
            };
            let artifact_id = artifact.model_id.clone();
            download_and_verify_model(&client, &artifact, &self.models_dir, &listener)
                .await
                .map_err(|e| anyhow!("Failed to pull '{artifact_id}': {e}"))?;
            downloaded_artifacts.push(artifact_id);
        }

        Ok(PullResult {
            id: entry.id.clone(),
            downloaded_artifacts,
            models_dir: self.models_dir.clone(),
        })
    }

    /// Primitive 4a: Load a model tier and optional PEFT/GGUF LoRA adapter.
    pub fn load(&mut self, tier: &str, lora: Option<&str>) -> Result<LoadedModel> {
        let paths: TierPaths =
            resolve_tier_paths(&self.models_dir, tier).map_err(|e| anyhow!(e))?;
        if !paths.primary_model.is_file() {
            return Err(anyhow!(
                "Model file not found for tier '{}': {}",
                paths.tier_id,
                paths.primary_model.display()
            ));
        }
        if !paths.tokenizer.is_file() {
            return Err(anyhow!(
                "Tokenizer file not found for tier '{}': {}",
                paths.tier_id,
                paths.tokenizer.display()
            ));
        }

        let mut lora_path = None;
        let mut lora_fallback_reason = None;
        if let Some(lora_name) = lora.filter(|s| !s.trim().is_empty()) {
            if let Some(resolved) = resolve_lora_path(&self.models_dir, lora_name) {
                lora_path = Some(resolved);
            } else {
                lora_fallback_reason = Some(format!(
                    "LoRA '{lora_name}' not found; falling back to base model"
                ));
            }
        }

        let loaded = LoadedModel {
            tier_id: paths.tier_id,
            primary_model: paths.primary_model,
            secondary_model: paths.secondary_model.filter(|p| p.is_file()),
            tokenizer: paths.tokenizer,
            lora_path,
            lora_fallback_reason,
        };
        self.loaded = Some(loaded.clone());
        Ok(loaded)
    }

    /// Primitive 4b: Unload the currently active model/tier.
    pub fn unload(&mut self) {
        self.loaded = None;
    }

    /// Primitive 5: Stream tokens with Scout→Builder / Orca pod routing, optional `--verify` healing,
    /// and automatic LoRA→base fallback.
    pub async fn generate_stream<F>(
        &self,
        prompt: &str,
        opts: GenerateOpts,
        mut on_token: F,
    ) -> Result<GenerateSummary>
    where
        F: FnMut(&str) + Send,
    {
        let loaded = self
            .loaded
            .as_ref()
            .ok_or_else(|| anyhow!("No model loaded; call load(tier, lora) first"))?;

        // Natural teaching capture + memory retrieval
        let mut mem_block = String::new();
        if opts.use_memory {
            if let Some((trigger, fact)) = extract_natural_teaching(prompt) {
                let _ = append_memory(
                    &self.memory_file,
                    "global",
                    &trigger,
                    &fact,
                    "natural_teach",
                    true,
                );
            }
            let mut memories = retrieve_memories(&self.memory_file, prompt, 3);
            memories.retain(|m| m.source != "healed");
            if !memories.is_empty() {
                let lines: Vec<String> = memories
                    .iter()
                    .map(|m| format!("- {}: {}", m.trigger, m.content))
                    .collect();
                mem_block = format!(
                    "[Known User Facts / Taught Memories]\n{}\n\n",
                    lines.join("\n")
                );
            }
        }

        // Select execution model & system prompt (Orca XS pod routing vs Mink/Owl)
        let mut routed_pod = None;
        let mut exec_model = loaded.primary_model.clone();
        let mut system_prompt =
            "You are a helpful, concise, accurate Nio AI assistant.".to_string();

        if loaded.tier_id == "orca-xs" {
            let mut lead_engine =
                AstEngine::from_paths(loaded.primary_model.clone(), loaded.tokenizer.clone());
            lead_engine.set_device_preference(self.device_pref.into());
            let route_prompt = format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
                lead_system_prompt()
            );
            let mut raw_route = String::new();
            if let Ok(mut rx) = lead_engine
                .generate_stream(route_prompt, 12, 0.0, 0.9)
                .await
            {
                while let Some(tok) = rx.recv().await {
                    raw_route.push_str(&tok);
                }
            }
            let pod = parse_lead_route(&raw_route);
            routed_pod = Some(pod.to_string());
            let xs_dir = resolve_orca_xs_dir(&self.models_dir);
            let pod_path = pod_gguf_path(&xs_dir, pod);
            if pod_path.is_file() {
                exec_model = pod_path;
            } else if let Some(sec) = &loaded.secondary_model {
                exec_model = sec.clone();
            }
            system_prompt = system_prompt_for_pod(pod).to_string();
        } else if loaded.tier_id.starts_with("rhino") {
            let mut lead_engine =
                AstEngine::from_paths(loaded.primary_model.clone(), loaded.tokenizer.clone());
            lead_engine.set_device_preference(self.device_pref.into());
            let route_prompt = format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\nrhino-",
                rhino_lead_system_prompt()
            );
            let mut raw_route = String::from("rhino-");
            if let Ok(mut rx) = lead_engine.generate_stream(route_prompt, 4, 0.0, 0.9).await {
                while let Some(tok) = rx.recv().await {
                    raw_route.push_str(&tok);
                }
            }
            let role = parse_rhino_route(&raw_route);
            routed_pod = Some(role.to_string());
            let max_tier = matches!(loaded.tier_id.as_str(), "rhino-max" | "rhino-pro-max");
            let is_pro = matches!(
                loaded.tier_id.as_str(),
                "rhino-pro-flash" | "rhino-pro" | "rhino-pro-max"
            );
            let role_path = if loaded.tier_id.ends_with("-flash") && role == "rhino-lead" {
                loaded.primary_model.clone()
            } else {
                self.models_dir
                    .join(rhino_role_gguf_name(role, max_tier, is_pro))
            };
            if role_path.is_file() {
                exec_model = role_path;
            } else if let Some(sec) = &loaded.secondary_model {
                exec_model = sec.clone();
            }
            system_prompt = system_prompt_for_rhino(role).to_string();
        } else if loaded.tier_id.starts_with("mink") {
            if let Some(builder) = &loaded.secondary_model {
                if builder.is_file() && prompt.len() > 80 {
                    exec_model = builder.clone();
                }
            }
            system_prompt = "You are Nio Mink (vMicroLM-Growth), created by Nio Labs. Be natural, concise, and accurate.".to_string();
        }

        let effective_lora = opts
            .lora
            .as_deref()
            .and_then(|name| resolve_lora_path(&self.models_dir, name))
            .or_else(|| loaded.lora_path.clone());
        let lora_fell_back = loaded.lora_fallback_reason.is_some()
            || (opts.lora.is_some() && effective_lora.is_none());

        let formatted_prompt = format!(
            "<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{mem_block}{prompt}<|im_end|>\n<|im_start|>assistant\n"
        );

        let mut engine = AstEngine::from_paths(exec_model.clone(), loaded.tokenizer.clone());
        engine.set_device_preference(self.device_pref.into());

        let mut rx = engine
            .generate_stream(
                formatted_prompt,
                opts.max_tokens,
                opts.temperature,
                opts.top_p,
            )
            .await?;

        let mut full_text = String::new();
        while let Some(chunk) = rx.recv().await {
            full_text.push_str(&chunk);
            on_token(&chunk);
        }

        // Optional --verify healing pass via injected VerifyHook
        let mut healed = false;
        if opts.verify {
            if let Some(hook) = &self.verify_hook {
                if let Err(err) = hook.verify(&full_text) {
                    let concise = compact_verify_issue(&err);
                    let heal_prompt = format!(
                        "<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\nFix the following issue in your previous answer:\nIssue: {concise}\n\nOriginal request: {prompt}\n\nPrevious draft:\n{full_text}<|im_end|>\n<|im_start|>assistant\n"
                    );
                    if let Ok(mut heal_rx) = engine
                        .generate_stream(heal_prompt, opts.max_tokens, 0.0, opts.top_p)
                        .await
                    {
                        let mut healed_text = String::new();
                        on_token("\n\n[Mink Heal]\n");
                        while let Some(chunk) = heal_rx.recv().await {
                            healed_text.push_str(&chunk);
                            on_token(&chunk);
                        }
                        if !healed_text.trim().is_empty() {
                            full_text = healed_text;
                            healed = true;
                        }
                    }
                }
            }
        }

        Ok(GenerateSummary {
            tier_id: loaded.tier_id.clone(),
            routed_pod,
            used_lora: effective_lora,
            lora_fell_back_to_base: lora_fell_back,
            healed,
            text: full_text,
        })
    }

    /// Primitive 6a: Write a fact into local episodic memory (`mink_memory.jsonl`).
    pub fn teach(&self, trigger: &str, fact: &str) -> Result<MinkMemory> {
        append_memory(&self.memory_file, "global", trigger, fact, "teach", true)
            .map_err(|e| anyhow!(e))
    }

    /// Primitive 6b: Read all stored episodic memories (`mink_memory.jsonl`).
    pub fn memories(&self) -> Vec<MinkMemory> {
        load_memories(&self.memory_file)
    }
}

/// Thread-safe shared wrapper convenient for FFI & Tauri app state.
pub type SharedNioSdk = Arc<Mutex<NioSdk>>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sdk_init_catalog_teach_and_memories() {
        let dir = std::env::temp_dir().join(format!("nioxs_sdk_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let sdk = NioSdk::init(dir.clone(), DevicePref::Auto).expect("init sdk");
        let cat = sdk.catalog();
        assert!(cat.iter().any(|c| c.id == "orca-xs"));
        assert!(cat.iter().any(|c| c.id == "mink-1.5b"));
        assert!(cat.iter().any(|c| c.id == "owl"));

        let saved = sdk.teach("preferred language", "Rust").expect("teach");
        assert_eq!(saved.content, "Rust");
        let all = sdk.memories();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].trigger, "preferred language");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
