//! FFI bindings to the Zig SIMD kernels in `crates/engine-zig`.

#[cfg(has_zig_kernels)]
use crate::quants::BlockQ8_K;

#[cfg(has_zig_kernels)]
unsafe extern "C" {
    pub fn nio_zig_vec_dot_q4_k_q8_k(w_ptr: *const u8, x_ptr: *const BlockQ8_K, nb: usize) -> f32;
    pub fn nio_zig_vec_dot_q4_k_q8_k_2tok(
        w_ptr: *const u8,
        x0_ptr: *const BlockQ8_K,
        x1_ptr: *const BlockQ8_K,
        nb: usize,
        out0: *mut f32,
        out1: *mut f32,
    );
    pub fn nio_zig_vec_dot_q4_k_q8_k_4tok(
        w_ptr: *const u8,
        x0_ptr: *const BlockQ8_K,
        x1_ptr: *const BlockQ8_K,
        x2_ptr: *const BlockQ8_K,
        x3_ptr: *const BlockQ8_K,
        nb: usize,
        out4: *mut f32,
    );
    pub fn nio_zig_vec_dot_q6_k_q8_k(w_ptr: *const u8, x_ptr: *const BlockQ8_K, nb: usize) -> f32;
    pub fn nio_zig_vec_dot_q6_k_q8_k_2tok(
        w_ptr: *const u8,
        x0_ptr: *const BlockQ8_K,
        x1_ptr: *const BlockQ8_K,
        nb: usize,
        out0: *mut f32,
        out1: *mut f32,
    );
    pub fn nio_zig_vec_dot_q6_k_q8_k_4tok(
        w_ptr: *const u8,
        x0_ptr: *const BlockQ8_K,
        x1_ptr: *const BlockQ8_K,
        x2_ptr: *const BlockQ8_K,
        x3_ptr: *const BlockQ8_K,
        nb: usize,
        out4: *mut f32,
    );
    pub fn nio_zig_vec_dot_q5_k_q8_k(w_ptr: *const u8, x_ptr: *const BlockQ8_K, nb: usize) -> f32;
    pub fn nio_zig_vec_dot_q5_k_q8_k_2tok(
        w_ptr: *const u8,
        x0_ptr: *const BlockQ8_K,
        x1_ptr: *const BlockQ8_K,
        nb: usize,
        out0: *mut f32,
        out1: *mut f32,
    );
}

/// Returns true when Zig SIMD kernels are compiled in and supported by the host CPU.
#[inline(always)]
pub fn zig_simd_supported() -> bool {
    #[cfg(not(has_zig_kernels))]
    {
        false
    }
    #[cfg(all(has_zig_kernels, target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
    }
    #[cfg(all(has_zig_kernels, not(target_arch = "x86_64")))]
    {
        true
    }
}

#[cfg(all(test, has_zig_kernels))]
mod tests {
    use super::*;
    use crate::quants::BlockQ8_K;
    use candle_core::quantized::k_quants::{BlockQ4K, BlockQ5K, BlockQ6K, BlockQ8K, GgmlType};

    fn make_q8k(seed: i8) -> [BlockQ8_K; 2] {
        let mut b = [BlockQ8_K {
            d: 0.25,
            qs: [0; 256],
            bsums: [0; 16],
        }; 2];
        for (bi, blk) in b.iter_mut().enumerate() {
            blk.d = 0.125 * (bi as f32 + 1.0);
            for (i, q) in blk.qs.iter_mut().enumerate() {
                let v = ((i as i32 * 7 + seed as i32 + bi as i32 * 13) % 21) - 10;
                *q = v as i8;
                blk.bsums[i / 16] += v as i16;
            }
        }
        b
    }

    #[test]
    fn zig_q4k_q6k_q5k_match_candle_reference() {
        if !zig_simd_supported() {
            return;
        }
        let nb = 2usize;
        let n_cols = nb * 256;
        let x0 = make_q8k(3);
        let x1 = make_q8k(-5);
        let x2 = make_q8k(7);
        let x3 = make_q8k(11);

        let y0 = unsafe { std::slice::from_raw_parts(x0.as_ptr() as *const BlockQ8K, nb) };
        let y1 = unsafe { std::slice::from_raw_parts(x1.as_ptr() as *const BlockQ8K, nb) };
        let y2 = unsafe { std::slice::from_raw_parts(x2.as_ptr() as *const BlockQ8K, nb) };
        let y3 = unsafe { std::slice::from_raw_parts(x3.as_ptr() as *const BlockQ8K, nb) };

        // Q4_K (144 bytes/block)
        let mut w4 = vec![0u8; nb * 144];
        for b in 0..nb {
            w4[b * 144..b * 144 + 2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
            w4[b * 144 + 2..b * 144 + 4].copy_from_slice(&half::f16::from_f32(0.1).to_le_bytes());
            for i in 4..144 {
                w4[b * 144 + i] = ((i * 17 + b * 31) & 0xFF) as u8;
            }
        }
        let ref4: Vec<f32> = [y0, y1, y2, y3]
            .iter()
            .map(|y| {
                let xs = unsafe { std::slice::from_raw_parts(w4.as_ptr() as *const BlockQ4K, nb) };
                BlockQ4K::vec_dot(n_cols, xs, y).unwrap()
            })
            .collect();
        let mut out4 = [0.0f32; 4];
        unsafe {
            nio_zig_vec_dot_q4_k_q8_k_4tok(
                w4.as_ptr(),
                x0.as_ptr(),
                x1.as_ptr(),
                x2.as_ptr(),
                x3.as_ptr(),
                nb,
                out4.as_mut_ptr(),
            );
        }
        for i in 0..4 {
            assert!(
                (out4[i] - ref4[i]).abs() < 0.05,
                "Q4_K[{i}]: zig={} ref={}",
                out4[i],
                ref4[i]
            );
        }

        // Q6_K (210 bytes/block)
        let mut w6 = vec![0u8; nb * 210];
        for b in 0..nb {
            for i in 0..208 {
                w6[b * 210 + i] = ((i * 13 + b * 29) & 0xFF) as u8;
            }
            w6[b * 210 + 208..b * 210 + 210]
                .copy_from_slice(&half::f16::from_f32(0.25).to_le_bytes());
        }
        let ref6: Vec<f32> = [y0, y1, y2, y3]
            .iter()
            .map(|y| {
                let xs = unsafe { std::slice::from_raw_parts(w6.as_ptr() as *const BlockQ6K, nb) };
                BlockQ6K::vec_dot(n_cols, xs, y).unwrap()
            })
            .collect();
        let mut out6 = [0.0f32; 4];
        unsafe {
            nio_zig_vec_dot_q6_k_q8_k_4tok(
                w6.as_ptr(),
                x0.as_ptr(),
                x1.as_ptr(),
                x2.as_ptr(),
                x3.as_ptr(),
                nb,
                out6.as_mut_ptr(),
            );
        }
        for i in 0..4 {
            assert!(
                (out6[i] - ref6[i]).abs() < 0.05,
                "Q6_K[{i}]: zig={} ref={}",
                out6[i],
                ref6[i]
            );
        }

        // Q5_K (176 bytes/block)
        let mut w5 = vec![0u8; nb * 176];
        for b in 0..nb {
            w5[b * 176..b * 176 + 2].copy_from_slice(&half::f16::from_f32(0.4).to_le_bytes());
            w5[b * 176 + 2..b * 176 + 4].copy_from_slice(&half::f16::from_f32(0.1).to_le_bytes());
            for i in 4..176 {
                w5[b * 176 + i] = ((i * 19 + b * 23) & 0xFF) as u8;
            }
        }
        let xs5 = unsafe { std::slice::from_raw_parts(w5.as_ptr() as *const BlockQ5K, nb) };
        let ref5_0 = BlockQ5K::vec_dot(n_cols, xs5, y0).unwrap();
        let ref5_1 = BlockQ5K::vec_dot(n_cols, xs5, y1).unwrap();
        let (mut z5_0, mut z5_1) = (0.0f32, 0.0f32);
        unsafe {
            nio_zig_vec_dot_q5_k_q8_k_2tok(
                w5.as_ptr(),
                x0.as_ptr(),
                x1.as_ptr(),
                nb,
                &mut z5_0,
                &mut z5_1,
            );
        }
        assert!(
            (z5_0 - ref5_0).abs() < 0.05,
            "Q5_K[0]: zig={z5_0} ref={ref5_0}"
        );
        assert!(
            (z5_1 - ref5_1).abs() < 0.05,
            "Q5_K[1]: zig={z5_1} ref={ref5_1}"
        );
    }
}
