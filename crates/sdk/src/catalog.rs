//! Model & LoRA adapter catalog for `Orca`, `Mink`, and `Owl` tiers.

use crate::routing::resolve_tier_paths;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelFamily {
    Orca,
    Mink,
    Owl,
    Rhino,
    LoraBundle,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CatalogEntry {
    pub id: String,
    pub name: String,
    pub family: ModelFamily,
    pub approx_size_mb: u64,
    pub recommended_ram_mb: u64,
    pub web_compatible: bool,
    pub mobile_compatible: bool,
    pub description: String,
    pub artifact_prefixes: Vec<String>,
    pub installed: bool,
}

/// Returns the catalog of supported Orca, Mink, Owl tiers and LoRA bundles,
/// annotated with whether each entry is already present in `models_dir`.
pub fn build_catalog(models_dir: &Path) -> Vec<CatalogEntry> {
    let entries = vec![
        (
            "orca-xs",
            "Orca XS (135M Micro-Pod Fleet)",
            ModelFamily::Orca,
            95,
            300,
            true,
            true,
            "Ultra-light 135M sequential micro-pod fleet (Lead + 12 specialist pods).",
            vec!["orca-xs-"],
        ),
        (
            "orca-nano",
            "Orca Nano (0.5B Pod Fleet)",
            ModelFamily::Orca,
            380,
            580,
            true,
            true,
            "Fast 0.5B Q4_K_M compiler pod fleet.",
            vec!["orca-nano-"],
        ),
        (
            "orca-mini",
            "Orca Mini (1.5B Pod Fleet)",
            ModelFamily::Orca,
            940,
            1840,
            false,
            true,
            "1.5B Q4_K_M 12-pod coding & reasoning fleet.",
            vec!["orca-mini-"],
        ),
        (
            "mink-xs",
            "Mink XS (2x135M Edge Companion)",
            ModelFamily::Mink,
            150,
            334,
            true,
            true,
            "Edge companion for fast chat, memory recall, and light helpers.",
            vec!["mink-xs-"],
        ),
        (
            "mink-s",
            "Mink S (0.5B IQ3_XXS Reflex)",
            ModelFamily::Mink,
            280,
            624,
            true,
            true,
            "0.5B IQ3_XXS reflex model with Wave 1 LoRA support.",
            vec!["mink-s-reflex"],
        ),
        (
            "mink-1.5b",
            "Mink 1.5B (0.5B Scout + 1.5B Builder)",
            ModelFamily::Mink,
            1200,
            1900,
            true,
            true,
            "Self-healing hybrid Scout + Builder with bounded <think> & episodic memory.",
            vec!["mink-scout-", "mink-builder-"],
        ),
        (
            "mink-pro-3b",
            "Mink Pro 3B",
            ModelFamily::Mink,
            1950,
            2800,
            false,
            false,
            "High-capacity 3B Mink builder for desktop & WebGPU-capable workstations.",
            vec!["mink-pro-3b"],
        ),
        (
            "owl-xs",
            "Owl XS (135M Atlas)",
            ModelFamily::Owl,
            85,
            250,
            true,
            true,
            "135M edge encyclopedic & storytelling companion.",
            vec!["owl-xs-135m"],
        ),
        (
            "owl",
            "Owl (0.5B Atlas)",
            ModelFamily::Owl,
            350,
            600,
            true,
            true,
            "0.5B encyclopedic world-knowledge & CSV/Math guard companion.",
            vec!["owl-0.5b"],
        ),
        (
            "rhino-flash",
            "Herd of Rhino Flash (0.6B Lead + 1.7B Specialist)",
            ModelFamily::Rhino,
            1500,
            2400,
            true,
            true,
            "Fast-TTFT Rhino Herd pairing 0.6B rhino-lead with 1.7B specialist (--flash).",
            vec!["rhino-lead-0.6b", "rhino-think-1.7b"],
        ),
        (
            "rhino-pro-flash",
            "Herd of Rhino Pro Flash (0.6B Lead + 1.7B Uncensored)",
            ModelFamily::Rhino,
            1500,
            2400,
            true,
            true,
            "Fast-TTFT Rhino Pro Herd pairing 0.6B rhino-lead with 1.7B uncensored specialist (--flash).",
            vec!["rhino-lead-0.6b", "rhino-think-pro-1.7b"],
        ),
        (
            "rhino",
            "Herd of Rhino (2×1.7B Parallel)",
            ModelFamily::Rhino,
            2200,
            3100,
            true,
            true,
            "13-member shared Qwen3-1.7B Herd running 2×1.7B parallel across Desktop, WebGPU, and Mobile.",
            vec!["rhino-lead-1.7b", "rhino-think-1.7b"],
        ),
        (
            "rhino-pro",
            "Herd of Rhino Pro (2×1.7B Uncensored)",
            ModelFamily::Rhino,
            2200,
            3100,
            true,
            true,
            "Shared Herd + uncensored qa-pro / think-pro / sec-pro overrides (~0% false refusals).",
            vec!["rhino-lead-1.7b", "rhino-think-pro-1.7b"],
        ),
        (
            "rhino-max",
            "Herd of Rhino Max (2×4B Parallel)",
            ModelFamily::Rhino,
            5000,
            6200,
            false,
            false,
            "High-capacity 2×4B Qwen3-4B-2507 parallel Herd (--max).",
            vec!["rhino-lead-4b", "rhino-think-4b"],
        ),
        (
            "rhino-pro-max",
            "Herd of Rhino Pro Max (2×4B Uncensored)",
            ModelFamily::Rhino,
            5000,
            6200,
            false,
            false,
            "High-capacity 2×4B uncensored Rhino Pro Herd (--max).",
            vec!["rhino-lead-4b", "rhino-think-pro-4b"],
        ),
        (
            "mink_loras",
            "Mink LoRA Adapter Pack",
            ModelFamily::LoraBundle,
            120,
            128,
            true,
            true,
            "Domain-specialized PEFT/GGUF LoRA adapters for Mink tiers.",
            vec!["mink-lora"],
        ),
    ];

    entries
        .into_iter()
        .map(
            |(
                id,
                name,
                family,
                approx_size_mb,
                recommended_ram_mb,
                web_ok,
                mob_ok,
                desc,
                prefixes,
            )| {
                let installed = if id == "mink_loras" {
                    let dir = models_dir.join("mink_loras");
                    dir.is_dir()
                        && std::fs::read_dir(&dir)
                            .map(|mut rd| rd.next().is_some())
                            .unwrap_or(false)
                } else {
                    resolve_tier_paths(models_dir, id)
                        .map(|tp| tp.primary_model.is_file())
                        .unwrap_or(false)
                };
                CatalogEntry {
                    id: id.to_string(),
                    name: name.to_string(),
                    family,
                    approx_size_mb,
                    recommended_ram_mb,
                    web_compatible: web_ok,
                    mobile_compatible: mob_ok,
                    description: desc.to_string(),
                    artifact_prefixes: prefixes.into_iter().map(str::to_string).collect(),
                    installed,
                }
            },
        )
        .collect()
}
