//! # Orca XS (`135M` Sequential Micro-Pod Fleet)
//!
//! Re-exports shared routing & path resolution from `nioxs_sdk::routing`.

pub use nioxs_sdk::routing::{
    ORCA_XS_PODS, compact_verify_issue, lead_system_prompt, parse_guard_verdict, parse_lead_route,
    parse_web_scout, pod_gguf_path, resolve_orca_xs_dir, system_prompt_for_pod,
};
