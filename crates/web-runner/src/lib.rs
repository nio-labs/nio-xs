//! # `nioxs-web-runner` — Prototype Rust + WGSL WebGPU `.gguf` Runner
//!
//! Provides WASM-safe GGUF header/tensor parsing, `Q4_K` dequantization reference,
//! and WGSL WebGPU compute shaders (`q4_k_matvec`, `rmsnorm`, `swiglu`).

pub mod gguf;
pub mod q4_k;

pub const WGSL_Q4_K_MATVEC: &str = include_str!("shaders/q4_k_matvec.wgsl");
pub const WGSL_RMSNORM: &str = include_str!("shaders/rmsnorm.wgsl");
pub const WGSL_SWIGLU: &str = include_str!("shaders/swiglu.wgsl");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_minimal_gguf_v3_header() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&0u64.to_le_bytes()); // 0 tensors
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 kv
        // key: "general.architecture"
        let key = b"general.architecture";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key);
        buf.extend_from_slice(&8u32.to_le_bytes()); // String
        let val = b"qwen2";
        buf.extend_from_slice(&(val.len() as u64).to_le_bytes());
        buf.extend_from_slice(val);

        let hdr = gguf::parse_gguf_header(&buf).expect("parse gguf");
        assert_eq!(hdr.version, 3);
        assert_eq!(
            hdr.metadata.get("general.architecture"),
            Some(&gguf::GgufValue::String("qwen2".to_string()))
        );
    }

    #[test]
    fn q4_k_dequant_and_matvec_sanity() {
        let mut block = [0u8; q4_k::Q4_K_BLOCK_BYTES];
        // d = 1.0 (0x3C00), dmin = 0.0 (0x0000)
        block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        block[2..4].copy_from_slice(&0x0000u16.to_le_bytes());
        // scale[0] = 1
        block[4] = 1;
        // qs[0] = 0x23 -> low=3, high=2 (note high uses scale[1]=0 here)
        block[16] = 0x23;

        let x = vec![1.0f32; 256];
        let y = q4_k::matvec_q4_k(&block, &x, 1, 1).expect("matvec");
        assert!((y[0] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn shaders_are_embedded() {
        assert!(WGSL_Q4_K_MATVEC.contains("@workgroup_size(64)"));
        assert!(WGSL_RMSNORM.contains("inverseSqrt"));
        assert!(WGSL_SWIGLU.contains("exp(-g)"));
    }
}
