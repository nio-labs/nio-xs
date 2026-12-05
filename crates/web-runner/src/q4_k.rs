//! Pure-Rust `Q4_K` super-block dequantization & matvec reference matching `q4_k_matvec.wgsl`.

pub const Q4_K_BLOCK_SIZE: usize = 256;
pub const Q4_K_BLOCK_BYTES: usize = 144;

/// IEEE-754 half-precision (`f16`) to `f32` conversion (no external crates required).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x3FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut f = frac;
        let mut e = -14i32;
        while (f & 0x400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x3FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits((sign << 31) | f32_exp | (f << 13));
    }
    if exp == 31 {
        let f32_exp = 0xFFu32 << 23;
        return f32::from_bits((sign << 31) | f32_exp | (frac << 13));
    }
    let f32_exp = (exp + 112) << 23;
    f32::from_bits((sign << 31) | f32_exp | (frac << 13))
}

/// Dequantizes a single 144-byte `Q4_K` super-block into 256 `f32` values.
pub fn dequant_q4_k_block(block: &[u8; Q4_K_BLOCK_BYTES], out: &mut [f32; Q4_K_BLOCK_SIZE]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let scales = &block[4..16];
    let qs = &block[16..144];

    for j in 0..4 {
        let is0 = j * 2;
        let is1 = is0 + 1;

        let (sc0, mn0) = unpack_scale_min_6bit(scales, is0);
        let (sc1, mn1) = unpack_scale_min_6bit(scales, is1);

        let d0 = d * (sc0 as f32);
        let m0 = dmin * (mn0 as f32);
        let d1 = d * (sc1 as f32);
        let m1 = dmin * (mn1 as f32);

        let q_slice = &qs[j * 32..(j + 1) * 32];
        let out_base = j * 64;
        for l in 0..32 {
            let qb = q_slice[l];
            out[out_base + l] = d0 * ((qb & 0x0F) as f32) - m0;
            out[out_base + 32 + l] = d1 * ((qb >> 4) as f32) - m1;
        }
    }
}

fn unpack_scale_min_6bit(scales: &[u8], idx: usize) -> (u8, u8) {
    if idx < 4 {
        (scales[idx] & 63, scales[idx + 4] & 63)
    } else {
        let sc = (scales[idx + 4] & 0x0F) | ((scales[idx - 4] >> 6) << 4);
        let mn = (scales[idx + 4] >> 4) | ((scales[idx] >> 6) << 4);
        (sc, mn)
    }
}

/// CPU reference for `q4_k_matvec.wgsl`: `y[row] = dot(W_q4k[row, :], x[:])`.
pub fn matvec_q4_k(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    blocks_per_row: usize,
) -> Result<Vec<f32>, String> {
    let expected_cols = blocks_per_row * Q4_K_BLOCK_SIZE;
    if x.len() != expected_cols {
        return Err(format!(
            "x len {} != expected_cols {}",
            x.len(),
            expected_cols
        ));
    }
    let expected_bytes = rows * blocks_per_row * Q4_K_BLOCK_BYTES;
    if weights.len() < expected_bytes {
        return Err(format!(
            "weights bytes {} < expected_bytes {}",
            weights.len(),
            expected_bytes
        ));
    }

    let mut y = vec![0.0f32; rows];
    let mut deq = [0.0f32; Q4_K_BLOCK_SIZE];
    for (row, y_out) in y.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for blk in 0..blocks_per_row {
            let off = (row * blocks_per_row + blk) * Q4_K_BLOCK_BYTES;
            let block: &[u8; Q4_K_BLOCK_BYTES] = weights[off..off + Q4_K_BLOCK_BYTES]
                .try_into()
                .map_err(|_| "slice len error".to_string())?;
            dequant_q4_k_block(block, &mut deq);
            let x_slice = &x[blk * Q4_K_BLOCK_SIZE..(blk + 1) * Q4_K_BLOCK_SIZE];
            for i in 0..Q4_K_BLOCK_SIZE {
                acc += deq[i] * x_slice[i];
            }
        }
        *y_out = acc;
    }
    Ok(y)
}
