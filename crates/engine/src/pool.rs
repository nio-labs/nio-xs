#![allow(unsafe_op_in_unsafe_fn)]

#[cfg(target_arch = "x86_64")]
use crate::quants::{self, BlockQ8_0, BlockQ8_K};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

pub const NUM_WORKERS: usize = 14;

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::GemvTask;

    #[test]
    fn vocabulary_kernels_use_one_repetition_penalty_without_frequency_subtraction() {
        use crate::quants::BlockQ8_0;
        if !is_x86_feature_detected!("avx2")
            || !is_x86_feature_detected!("fma")
            || !is_x86_feature_detected!("f16c")
        {
            return;
        }
        for columns in [64, 576, 896, 1536, 3072] {
            for iq4 in [false, true] {
                let blocks = columns / 32;
                let block_bytes = if iq4 { 18 } else { 34 };
                let row_bytes = blocks * block_bytes;
                let mut weights = vec![0u8; row_bytes * 3];
                for (row, score) in [10.0f32, 11.5, 1.0].iter().enumerate() {
                    for block in weights[row * row_bytes..(row + 1) * row_bytes]
                        .chunks_exact_mut(block_bytes)
                    {
                        block[..2].copy_from_slice(
                            &half::f16::from_f32(score / columns as f32).to_le_bytes(),
                        );
                        block[2..].fill(if iq4 { 0x88 } else { 1 });
                    }
                }
                let x = vec![
                    BlockQ8_0 {
                        d: 1.0,
                        qs: [1; 32]
                    };
                    blocks
                ];
                let history = [1u32, 1, 1];
                for penalty in [1.0, 1.1] {
                    let mut token = 99u32;
                    let mut score = f32::NEG_INFINITY;
                    macro_rules! task {
                        ($variant:ident) => {
                            GemvTask::$variant {
                                weight_ptr: weights.as_ptr() as usize,
                                x_blocks_ptr: x.as_ptr() as usize,
                                start_tok: 0,
                                vocab_count: 3,
                                bytes_per_token: row_bytes,
                                suppress_eos: false,
                                history_ptr: history.as_ptr() as usize,
                                history_len: history.len(),
                                suppressed_ptr: 0,
                                suppressed_len: 0,
                                repeat_penalty: penalty,
                                top_tok_ptr: &mut token as *mut _ as usize,
                                top_score_ptr: &mut score as *mut _ as usize,
                            }
                        };
                    }
                    let task = if iq4 {
                        task!(VocabIq4Nl)
                    } else {
                        task!(VocabQ8_0)
                    };
                    unsafe {
                        task.execute(0, 1);
                    }
                    assert_eq!(
                        token, 1,
                        "SIMD columns={columns}, iq4={iq4}, penalty={penalty}"
                    );
                    let native_score = score;
                    unsafe {
                        task.execute_scalar(0, 1);
                    }
                    assert_eq!(
                        token, 1,
                        "scalar columns={columns}, iq4={iq4}, penalty={penalty}"
                    );
                    assert!((score - native_score).abs() < 0.01);
                }
            }
        }
    }

    #[test]
    fn attention_handles_full_8192_token_context() {
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
            return;
        }
        for seq_len in [2049, 8192] {
            let q = vec![0.0f32; 8];
            let keys = vec![0.0f32; seq_len * 8];
            let values = vec![2.0f32; seq_len * 8];
            let mut output = vec![0.0f32; 8];
            let task = GemvTask::Attention {
                q_ptr: q.as_ptr() as usize,
                k_cache_ptr: keys.as_ptr() as usize,
                v_cache_ptr: values.as_ptr() as usize,
                out_ptr: output.as_mut_ptr() as usize,
                seq_len,
                n_head: 1,
                n_kv_head: 1,
                head_dim: 8,
            };
            unsafe { task.execute(0, 1) };
            assert!(output.iter().all(|&x| (x - 2.0).abs() < 0.001));
        }
    }
}

#[allow(dead_code)]
#[inline(always)]
fn worker_cpu_id(worker_id: usize) -> usize {
    worker_id % 18
}

#[inline(always)]
fn worker_bounds(total: usize, worker_id: usize, num_workers: usize) -> (usize, usize) {
    if num_workers <= 4 {
        let chunk = (total + num_workers - 1) / num_workers;
        return (
            (worker_id * chunk).min(total),
            ((worker_id + 1) * chunk).min(total),
        );
    }
    const P_WEIGHT: usize = 5;
    const E_WEIGHT: usize = 2;
    let total_weight = 4 * P_WEIGHT + (num_workers - 4) * E_WEIGHT;
    let cum_start = if worker_id < 4 {
        worker_id * P_WEIGHT
    } else {
        4 * P_WEIGHT + (worker_id - 4) * E_WEIGHT
    };
    let w = if worker_id < 4 { P_WEIGHT } else { E_WEIGHT };
    let cum_end = cum_start + w;
    let raw_start = (total * cum_start) / total_weight;
    let raw_end = if worker_id + 1 == num_workers {
        total
    } else {
        (total * cum_end) / total_weight
    };
    let start = if worker_id == 0 {
        0
    } else {
        (raw_start & !1).min(total)
    };
    let end = if worker_id + 1 == num_workers {
        total
    } else {
        (raw_end & !1).min(total)
    };
    (start, end.max(start))
}

#[derive(Clone, Copy)]
pub enum GemvTask {
    Iq4Nl {
        out_ptr: usize,
        weight_ptr: usize,
        x_blocks_ptr: usize,
        n_rows: usize,
        n_cols: usize,
    },
    QkvIq4Nl {
        q_ptr: usize,
        k_ptr: usize,
        v_ptr: usize,
        wq_ptr: usize,
        wk_ptr: usize,
        wv_ptr: usize,
        x_blocks_ptr: usize,
        q_rows: usize,
        k_rows: usize,
        v_rows: usize,
        n_cols: usize,
    },
    QkvIq3Xxs {
        q_ptr: usize,
        k_ptr: usize,
        v_ptr: usize,
        wq_ptr: usize,
        wk_ptr: usize,
        wv_ptr: usize,
        x_q8_k_ptr: usize,
        q_rows: usize,
        k_rows: usize,
        v_rows: usize,
        n_cols: usize,
    },
    GateUpIq4Nl {
        w1_out_ptr: usize,
        w3_out_ptr: usize,
        inter_out_ptr: usize,
        w1_ptr: usize,
        w3_ptr: usize,
        x_blocks_ptr: usize,
        n_rows: usize,
        n_cols: usize,
    },
    GateUpIq3Xxs {
        inter_out_ptr: usize,
        w1_ptr: usize,
        w3_ptr: usize,
        x_q8_k_ptr: usize,
        n_rows: usize,
        n_cols: usize,
    },
    GateUpIq3Xxs2Tokens {
        inter0_out_ptr: usize,
        inter1_out_ptr: usize,
        w1_ptr: usize,
        w3_ptr: usize,
        x0_q8_k_ptr: usize,
        x1_q8_k_ptr: usize,
        n_rows: usize,
        n_cols: usize,
    },
    GateUpIq3Xxs3Tokens {
        inter0_out_ptr: usize,
        inter1_out_ptr: usize,
        inter2_out_ptr: usize,
        w1_ptr: usize,
        w3_ptr: usize,
        x0_q8_k_ptr: usize,
        x1_q8_k_ptr: usize,
        x2_q8_k_ptr: usize,
        n_rows: usize,
        n_cols: usize,
    },
    Iq3Xxs {
        out_ptr: usize,
        weight_ptr: usize,
        x_q8_k_ptr: usize,
        n_rows: usize,
        n_cols: usize,
    },
    Iq3Xxs2Tokens {
        out0_ptr: usize,
        out1_ptr: usize,
        weight_ptr: usize,
        x0_q8_k_ptr: usize,
        x1_q8_k_ptr: usize,
        n_rows: usize,
        n_cols: usize,
    },
    Iq3Xxs3Tokens {
        out0_ptr: usize,
        out1_ptr: usize,
        out2_ptr: usize,
        weight_ptr: usize,
        x0_q8_k_ptr: usize,
        x1_q8_k_ptr: usize,
        x2_q8_k_ptr: usize,
        n_rows: usize,
        n_cols: usize,
    },
    QkvIq3Xxs2Tokens {
        q0_ptr: usize,
        q1_ptr: usize,
        k0_ptr: usize,
        k1_ptr: usize,
        v0_ptr: usize,
        v1_ptr: usize,
        wq_ptr: usize,
        wk_ptr: usize,
        wv_ptr: usize,
        x0_q8_k_ptr: usize,
        x1_q8_k_ptr: usize,
        q_rows: usize,
        k_rows: usize,
        v_rows: usize,
        n_cols: usize,
    },
    QkvIq3Xxs3Tokens {
        q0_ptr: usize,
        q1_ptr: usize,
        q2_ptr: usize,
        k0_ptr: usize,
        k1_ptr: usize,
        k2_ptr: usize,
        v0_ptr: usize,
        v1_ptr: usize,
        v2_ptr: usize,
        wq_ptr: usize,
        wk_ptr: usize,
        wv_ptr: usize,
        x0_q8_k_ptr: usize,
        x1_q8_k_ptr: usize,
        x2_q8_k_ptr: usize,
        q_rows: usize,
        k_rows: usize,
        v_rows: usize,
        n_cols: usize,
    },
    Q8_0 {
        out_ptr: usize,
        weight_ptr: usize,
        x_norm_ptr: usize,
        n_rows: usize,
        n_cols: usize,
    },
    VocabQ8_0 {
        weight_ptr: usize,
        x_blocks_ptr: usize,
        start_tok: usize,
        vocab_count: usize,
        bytes_per_token: usize,
        suppress_eos: bool,
        history_ptr: usize,
        history_len: usize,
        suppressed_ptr: usize,
        suppressed_len: usize,
        repeat_penalty: f32,
        top_tok_ptr: usize,
        top_score_ptr: usize,
    },
    VocabIq4Nl {
        weight_ptr: usize,
        x_blocks_ptr: usize,
        start_tok: usize,
        vocab_count: usize,
        bytes_per_token: usize,
        suppress_eos: bool,
        history_ptr: usize,
        history_len: usize,
        suppressed_ptr: usize,
        suppressed_len: usize,
        repeat_penalty: f32,
        top_tok_ptr: usize,
        top_score_ptr: usize,
    },
    Attention {
        q_ptr: usize,
        k_cache_ptr: usize,
        v_cache_ptr: usize,
        out_ptr: usize,
        seq_len: usize,
        n_head: usize,
        n_kv_head: usize,
        head_dim: usize,
    },
    GenericLinear {
        out_ptr: usize,
        weight_ptr: usize,
        x_f32_ptr: usize,
        x_q8_k_ptr: usize,
        x_q8_0_ptr: usize,
        n_rows: usize,
        n_cols: usize,
        dtype: u32,
    },
    GenericLinear2Tokens {
        out0_ptr: usize,
        out1_ptr: usize,
        weight_ptr: usize,
        x0_f32_ptr: usize,
        x1_f32_ptr: usize,
        x0_q8_k_ptr: usize,
        x1_q8_k_ptr: usize,
        x0_q8_0_ptr: usize,
        x1_q8_0_ptr: usize,
        n_rows: usize,
        n_cols: usize,
        dtype: u32,
    },
    GenericLinear3Tokens {
        out0_ptr: usize,
        out1_ptr: usize,
        out2_ptr: usize,
        weight_ptr: usize,
        x0_f32_ptr: usize,
        x1_f32_ptr: usize,
        x2_f32_ptr: usize,
        x0_q8_k_ptr: usize,
        x1_q8_k_ptr: usize,
        x2_q8_k_ptr: usize,
        x0_q8_0_ptr: usize,
        x1_q8_0_ptr: usize,
        x2_q8_0_ptr: usize,
        n_rows: usize,
        n_cols: usize,
        dtype: u32,
    },
    GenericLinearBatch {
        out_ptrs_ptr: usize,
        weight_ptr: usize,
        x_f32_ptrs_ptr: usize,
        x_q8_k_ptrs_ptr: usize,
        x_q8_0_ptrs_ptr: usize,
        batch_len: usize,
        n_rows: usize,
        n_cols: usize,
        dtype: u32,
    },
    VocabQ5K {
        weight_ptr: usize,
        x_q8_k_ptr: usize,
        n_cols: usize,
        start_tok: usize,
        vocab_count: usize,
        bytes_per_token: usize,
        suppress_eos: bool,
        history_ptr: usize,
        history_len: usize,
        suppressed_ptr: usize,
        suppressed_len: usize,
        repeat_penalty: f32,
        top_tok_ptr: usize,
        top_score_ptr: usize,
    },
}

impl GemvTask {
    #[inline(always)]
    pub fn is_heavy(&self) -> bool {
        match self {
            GemvTask::GenericLinear { n_rows, .. } => *n_rows >= 512,
            GemvTask::GenericLinear2Tokens { n_rows, .. } => *n_rows >= 512,
            GemvTask::GenericLinear3Tokens { n_rows, .. } => *n_rows >= 512,
            GemvTask::GenericLinearBatch {
                n_rows, batch_len, ..
            } => (*n_rows).saturating_mul(*batch_len) >= 512,
            GemvTask::Attention { seq_len, .. } => *seq_len >= 128,
            _ => true,
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl GemvTask {
    #[inline(always)]
    pub unsafe fn execute(&self, worker_id: usize, num_workers: usize) {
        match *self {
            GemvTask::Iq4Nl {
                out_ptr,
                weight_ptr,
                x_blocks_ptr,
                n_rows,
                n_cols,
            } => {
                let chunk = (n_rows + num_workers - 1) / num_workers;
                let start_r = (worker_id * chunk).min(n_rows);
                let end_r = ((worker_id + 1) * chunk).min(n_rows);
                let rows = end_r - start_r;
                if rows == 0 {
                    return;
                }
                let row_bytes = (n_cols / 32) * 18;
                let out_slice =
                    std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(start_r), rows);
                let weight_slice = std::slice::from_raw_parts(
                    (weight_ptr as *const u8).add(start_r * row_bytes),
                    rows * row_bytes,
                );
                let x_blocks =
                    std::slice::from_raw_parts(x_blocks_ptr as *const BlockQ8_0, n_cols / 32);
                quants::gemv_iq4_nl_prequant(out_slice, weight_slice, x_blocks, rows, n_cols);
            }
            GemvTask::QkvIq4Nl {
                q_ptr,
                k_ptr,
                v_ptr,
                wq_ptr,
                wk_ptr,
                wv_ptr,
                x_blocks_ptr,
                q_rows,
                k_rows,
                v_rows,
                n_cols,
            } => {
                let row_bytes = (n_cols / 32) * 18;
                let x_blocks =
                    std::slice::from_raw_parts(x_blocks_ptr as *const BlockQ8_0, n_cols / 32);

                // Q partition
                let q_chunk = (q_rows + num_workers - 1) / num_workers;
                let q_start = (worker_id * q_chunk).min(q_rows);
                let q_end = ((worker_id + 1) * q_chunk).min(q_rows);
                if q_end > q_start {
                    let out = std::slice::from_raw_parts_mut(
                        (q_ptr as *mut f32).add(q_start),
                        q_end - q_start,
                    );
                    let weights = std::slice::from_raw_parts(
                        (wq_ptr as *const u8).add(q_start * row_bytes),
                        (q_end - q_start) * row_bytes,
                    );
                    quants::gemv_iq4_nl_prequant(out, weights, x_blocks, q_end - q_start, n_cols);
                }

                // K partition
                let k_chunk = (k_rows + num_workers - 1) / num_workers;
                let k_start = (worker_id * k_chunk).min(k_rows);
                let k_end = ((worker_id + 1) * k_chunk).min(k_rows);
                if k_end > k_start {
                    let out = std::slice::from_raw_parts_mut(
                        (k_ptr as *mut f32).add(k_start),
                        k_end - k_start,
                    );
                    let weights = std::slice::from_raw_parts(
                        (wk_ptr as *const u8).add(k_start * row_bytes),
                        (k_end - k_start) * row_bytes,
                    );
                    quants::gemv_iq4_nl_prequant(out, weights, x_blocks, k_end - k_start, n_cols);
                }

                // V partition
                let v_chunk = (v_rows + num_workers - 1) / num_workers;
                let v_start = (worker_id * v_chunk).min(v_rows);
                let v_end = ((worker_id + 1) * v_chunk).min(v_rows);
                if v_end > v_start {
                    let out = std::slice::from_raw_parts_mut(
                        (v_ptr as *mut f32).add(v_start),
                        v_end - v_start,
                    );
                    let weights = std::slice::from_raw_parts(
                        (wv_ptr as *const u8).add(v_start * row_bytes),
                        (v_end - v_start) * row_bytes,
                    );
                    quants::gemv_iq4_nl_prequant(out, weights, x_blocks, v_end - v_start, n_cols);
                }
            }
            GemvTask::QkvIq3Xxs {
                q_ptr,
                k_ptr,
                v_ptr,
                wq_ptr,
                wk_ptr,
                wv_ptr,
                x_q8_k_ptr,
                q_rows,
                k_rows,
                v_rows,
                n_cols,
            } => {
                let row_bytes = (n_cols / 256) * 98;
                let x_q8_k = std::slice::from_raw_parts(
                    x_q8_k_ptr as *const BlockQ8_K,
                    (n_cols + 255) / 256,
                );

                // Q partition
                let (q_start, q_end) = worker_bounds(q_rows, worker_id, num_workers);
                if q_end > q_start {
                    let out = std::slice::from_raw_parts_mut(
                        (q_ptr as *mut f32).add(q_start),
                        q_end - q_start,
                    );
                    let weights = std::slice::from_raw_parts(
                        (wq_ptr as *const u8).add(q_start * row_bytes),
                        (q_end - q_start) * row_bytes,
                    );
                    quants::gemv_iq3_xxs_prequant(out, weights, x_q8_k, q_end - q_start, n_cols);
                }

                // K partition
                let (k_start, k_end) = worker_bounds(k_rows, worker_id, num_workers);
                if k_end > k_start {
                    let out = std::slice::from_raw_parts_mut(
                        (k_ptr as *mut f32).add(k_start),
                        k_end - k_start,
                    );
                    let weights = std::slice::from_raw_parts(
                        (wk_ptr as *const u8).add(k_start * row_bytes),
                        (k_end - k_start) * row_bytes,
                    );
                    quants::gemv_iq3_xxs_prequant(out, weights, x_q8_k, k_end - k_start, n_cols);
                }

                // V partition
                let (v_start, v_end) = worker_bounds(v_rows, worker_id, num_workers);
                if v_end > v_start {
                    let out = std::slice::from_raw_parts_mut(
                        (v_ptr as *mut f32).add(v_start),
                        v_end - v_start,
                    );
                    let weights = std::slice::from_raw_parts(
                        (wv_ptr as *const u8).add(v_start * row_bytes),
                        (v_end - v_start) * row_bytes,
                    );
                    quants::gemv_iq3_xxs_prequant(out, weights, x_q8_k, v_end - v_start, n_cols);
                }
            }
            GemvTask::QkvIq3Xxs2Tokens {
                q0_ptr,
                q1_ptr,
                k0_ptr,
                k1_ptr,
                v0_ptr,
                v1_ptr,
                wq_ptr,
                wk_ptr,
                wv_ptr,
                x0_q8_k_ptr,
                x1_q8_k_ptr,
                q_rows,
                k_rows,
                v_rows,
                n_cols,
            } => {
                let nb = (n_cols + 255) / 256;
                let row_bytes = nb * 98;
                let x0_q8_k = x0_q8_k_ptr as *const BlockQ8_K;
                let x1_q8_k = x1_q8_k_ptr as *const BlockQ8_K;

                // Q partition
                let (q_start, q_end) = worker_bounds(q_rows, worker_id, num_workers);
                if q_end > q_start {
                    let q0_base = (q0_ptr as *mut f32).add(q_start);
                    let q1_base = (q1_ptr as *mut f32).add(q_start);
                    let rows = q_end - q_start;
                    let mut j = 0;
                    while j + 1 < rows {
                        let r0 = q_start + j;
                        let w0_ptr = (wq_ptr as *const u8).add(r0 * row_bytes);
                        let w1_ptr = w0_ptr.add(row_bytes);
                        let (r0_t0, r0_t1, r1_t0, r1_t1) =
                            quants::vec_dot_iq3_xxs_q8_k_2rows_2tokens_avx2_ptr(
                                w0_ptr, w1_ptr, x0_q8_k, x1_q8_k, nb,
                            );
                        *q0_base.add(j) = r0_t0;
                        *q1_base.add(j) = r0_t1;
                        *q0_base.add(j + 1) = r1_t0;
                        *q1_base.add(j + 1) = r1_t1;
                        j += 2;
                    }
                    while j < rows {
                        let r = q_start + j;
                        let w_ptr = (wq_ptr as *const u8).add(r * row_bytes);
                        let (v0, v1) = quants::vec_dot_iq3_xxs_q8_k_2tokens_avx2_ptr(
                            w_ptr, x0_q8_k, x1_q8_k, nb,
                        );
                        *q0_base.add(j) = v0;
                        *q1_base.add(j) = v1;
                        j += 1;
                    }
                }

                // K partition
                let (k_start, k_end) = worker_bounds(k_rows, worker_id, num_workers);
                if k_end > k_start {
                    let k0_base = (k0_ptr as *mut f32).add(k_start);
                    let k1_base = (k1_ptr as *mut f32).add(k_start);
                    let rows = k_end - k_start;
                    let mut j = 0;
                    while j + 1 < rows {
                        let r0 = k_start + j;
                        let w0_ptr = (wk_ptr as *const u8).add(r0 * row_bytes);
                        let w1_ptr = w0_ptr.add(row_bytes);
                        let (r0_t0, r0_t1, r1_t0, r1_t1) =
                            quants::vec_dot_iq3_xxs_q8_k_2rows_2tokens_avx2_ptr(
                                w0_ptr, w1_ptr, x0_q8_k, x1_q8_k, nb,
                            );
                        *k0_base.add(j) = r0_t0;
                        *k1_base.add(j) = r0_t1;
                        *k0_base.add(j + 1) = r1_t0;
                        *k1_base.add(j + 1) = r1_t1;
                        j += 2;
                    }
                    while j < rows {
                        let r = k_start + j;
                        let w_ptr = (wk_ptr as *const u8).add(r * row_bytes);
                        let (v0, v1) = quants::vec_dot_iq3_xxs_q8_k_2tokens_avx2_ptr(
                            w_ptr, x0_q8_k, x1_q8_k, nb,
                        );
                        *k0_base.add(j) = v0;
                        *k1_base.add(j) = v1;
                        j += 1;
                    }
                }

                // V partition
                let (v_start, v_end) = worker_bounds(v_rows, worker_id, num_workers);
                if v_end > v_start {
                    let v0_base = (v0_ptr as *mut f32).add(v_start);
                    let v1_base = (v1_ptr as *mut f32).add(v_start);
                    let rows = v_end - v_start;
                    let mut j = 0;
                    while j + 1 < rows {
                        let r0 = v_start + j;
                        let w0_ptr = (wv_ptr as *const u8).add(r0 * row_bytes);
                        let w1_ptr = w0_ptr.add(row_bytes);
                        let (r0_t0, r0_t1, r1_t0, r1_t1) =
                            quants::vec_dot_iq3_xxs_q8_k_2rows_2tokens_avx2_ptr(
                                w0_ptr, w1_ptr, x0_q8_k, x1_q8_k, nb,
                            );
                        *v0_base.add(j) = r0_t0;
                        *v1_base.add(j) = r0_t1;
                        *v0_base.add(j + 1) = r1_t0;
                        *v1_base.add(j + 1) = r1_t1;
                        j += 2;
                    }
                    while j < rows {
                        let r = v_start + j;
                        let w_ptr = (wv_ptr as *const u8).add(r * row_bytes);
                        let (v0, v1) = quants::vec_dot_iq3_xxs_q8_k_2tokens_avx2_ptr(
                            w_ptr, x0_q8_k, x1_q8_k, nb,
                        );
                        *v0_base.add(j) = v0;
                        *v1_base.add(j) = v1;
                        j += 1;
                    }
                }
            }
            GemvTask::QkvIq3Xxs3Tokens {
                q0_ptr,
                q1_ptr,
                q2_ptr,
                k0_ptr,
                k1_ptr,
                k2_ptr,
                v0_ptr,
                v1_ptr,
                v2_ptr,
                wq_ptr,
                wk_ptr,
                wv_ptr,
                x0_q8_k_ptr,
                x1_q8_k_ptr,
                x2_q8_k_ptr,
                q_rows,
                k_rows,
                v_rows,
                n_cols,
            } => {
                let nb = (n_cols + 255) / 256;
                let row_bytes = nb * 98;
                let x0_q8_k = x0_q8_k_ptr as *const BlockQ8_K;
                let x1_q8_k = x1_q8_k_ptr as *const BlockQ8_K;
                let x2_q8_k = x2_q8_k_ptr as *const BlockQ8_K;

                // Q partition
                let (q_start, q_end) = worker_bounds(q_rows, worker_id, num_workers);
                if q_end > q_start {
                    let q0_base = (q0_ptr as *mut f32).add(q_start);
                    let q1_base = (q1_ptr as *mut f32).add(q_start);
                    let q2_base = (q2_ptr as *mut f32).add(q_start);
                    for j in 0..(q_end - q_start) {
                        let r = q_start + j;
                        let w_ptr = (wq_ptr as *const u8).add(r * row_bytes);
                        let (v0, v1, v2) = quants::vec_dot_iq3_xxs_q8_k_3tokens_avx2_ptr(
                            w_ptr, x0_q8_k, x1_q8_k, x2_q8_k, nb,
                        );
                        *q0_base.add(j) = v0;
                        *q1_base.add(j) = v1;
                        *q2_base.add(j) = v2;
                    }
                }

                // K partition
                let (k_start, k_end) = worker_bounds(k_rows, worker_id, num_workers);
                if k_end > k_start {
                    let k0_base = (k0_ptr as *mut f32).add(k_start);
                    let k1_base = (k1_ptr as *mut f32).add(k_start);
                    let k2_base = (k2_ptr as *mut f32).add(k_start);
                    for j in 0..(k_end - k_start) {
                        let r = k_start + j;
                        let w_ptr = (wk_ptr as *const u8).add(r * row_bytes);
                        let (v0, v1, v2) = quants::vec_dot_iq3_xxs_q8_k_3tokens_avx2_ptr(
                            w_ptr, x0_q8_k, x1_q8_k, x2_q8_k, nb,
                        );
                        *k0_base.add(j) = v0;
                        *k1_base.add(j) = v1;
                        *k2_base.add(j) = v2;
                    }
                }

                // V partition
                let (v_start, v_end) = worker_bounds(v_rows, worker_id, num_workers);
                if v_end > v_start {
                    let v0_base = (v0_ptr as *mut f32).add(v_start);
                    let v1_base = (v1_ptr as *mut f32).add(v_start);
                    let v2_base = (v2_ptr as *mut f32).add(v_start);
                    for j in 0..(v_end - v_start) {
                        let r = v_start + j;
                        let w_ptr = (wv_ptr as *const u8).add(r * row_bytes);
                        let (v0, v1, v2) = quants::vec_dot_iq3_xxs_q8_k_3tokens_avx2_ptr(
                            w_ptr, x0_q8_k, x1_q8_k, x2_q8_k, nb,
                        );
                        *v0_base.add(j) = v0;
                        *v1_base.add(j) = v1;
                        *v2_base.add(j) = v2;
                    }
                }
            }
            GemvTask::GateUpIq4Nl {
                inter_out_ptr,
                w1_ptr,
                w3_ptr,
                x_blocks_ptr,
                n_rows,
                n_cols,
                ..
            } => {
                let row_bytes = (n_cols / 32) * 18;
                let x_blocks =
                    std::slice::from_raw_parts(x_blocks_ptr as *const BlockQ8_0, n_cols / 32);
                let chunk = (n_rows + num_workers - 1) / num_workers;
                let start_r = (worker_id * chunk).min(n_rows);
                let end_r = ((worker_id + 1) * chunk).min(n_rows);
                let rows = end_r - start_r;
                if rows > 0 {
                    let weights1_ptr = (w1_ptr as *const u8).add(start_r * row_bytes);
                    let weights3_ptr = (w3_ptr as *const u8).add(start_r * row_bytes);
                    let inter = std::slice::from_raw_parts_mut(
                        (inter_out_ptr as *mut f32).add(start_r),
                        rows,
                    );

                    let nb = n_cols / 32;
                    if nb == 48 {
                        let mut x_qs = [core::arch::x86_64::_mm256_setzero_si256(); 48];
                        let mut x_d = [0.0f32; 48];
                        for i in 0..48 {
                            x_qs[i] = core::arch::x86_64::_mm256_loadu_si256(
                                x_blocks[i].qs.as_ptr() as *const core::arch::x86_64::__m256i,
                            );
                            x_d[i] = x_blocks[i].d;
                        }
                        let mut j = 0;
                        while j + 1 < rows {
                            let w1_r0 = weights1_ptr.add(j * 864);
                            let w1_r1 = weights1_ptr.add((j + 1) * 864);
                            let w3_r0 = weights3_ptr.add(j * 864);
                            let w3_r1 = weights3_ptr.add((j + 1) * 864);
                            let (w1_0, w1_1) = quants::vec_dot_iq4_nl_48blocks_2rows_avx2(
                                w1_r0, w1_r1, &x_qs, &x_d,
                            );
                            let (w3_0, w3_1) = quants::vec_dot_iq4_nl_48blocks_2rows_avx2(
                                w3_r0, w3_r1, &x_qs, &x_d,
                            );
                            inter[j] = quants::fast_silu(w1_0) * w3_0;
                            inter[j + 1] = quants::fast_silu(w1_1) * w3_1;
                            j += 2;
                        }
                        if j < rows {
                            let w1_r0 = weights1_ptr.add(j * 864);
                            let w3_r0 = weights3_ptr.add(j * 864);
                            let w1_0 = quants::vec_dot_iq4_nl_48blocks_avx2(w1_r0, &x_qs, &x_d);
                            let w3_0 = quants::vec_dot_iq4_nl_48blocks_avx2(w3_r0, &x_qs, &x_d);
                            inter[j] = quants::fast_silu(w1_0) * w3_0;
                        }
                    } else if nb == 28 {
                        let mut x_qs = [core::arch::x86_64::_mm256_setzero_si256(); 28];
                        let mut x_d = [0.0f32; 28];
                        for i in 0..28 {
                            x_qs[i] = core::arch::x86_64::_mm256_loadu_si256(
                                x_blocks[i].qs.as_ptr() as *const core::arch::x86_64::__m256i,
                            );
                            x_d[i] = x_blocks[i].d;
                        }
                        let mut j = 0;
                        while j + 1 < rows {
                            let w1_r0 = weights1_ptr.add(j * 504);
                            let w1_r1 = weights1_ptr.add((j + 1) * 504);
                            let w3_r0 = weights3_ptr.add(j * 504);
                            let w3_r1 = weights3_ptr.add((j + 1) * 504);
                            let (w1_0, w1_1) = quants::vec_dot_iq4_nl_28blocks_2rows_avx2(
                                w1_r0, w1_r1, &x_qs, &x_d,
                            );
                            let (w3_0, w3_1) = quants::vec_dot_iq4_nl_28blocks_2rows_avx2(
                                w3_r0, w3_r1, &x_qs, &x_d,
                            );
                            inter[j] = quants::fast_silu(w1_0) * w3_0;
                            inter[j + 1] = quants::fast_silu(w1_1) * w3_1;
                            j += 2;
                        }
                        if j < rows {
                            let w1_r0 = weights1_ptr.add(j * 504);
                            let w3_r0 = weights3_ptr.add(j * 504);
                            let w1_0 = quants::vec_dot_iq4_nl_28blocks_avx2(w1_r0, &x_qs, &x_d);
                            let w3_0 = quants::vec_dot_iq4_nl_28blocks_avx2(w3_r0, &x_qs, &x_d);
                            inter[j] = quants::fast_silu(w1_0) * w3_0;
                        }
                    } else if nb == 96 {
                        let mut x_qs = [core::arch::x86_64::_mm256_setzero_si256(); 96];
                        let mut x_d = [0.0f32; 96];
                        for i in 0..96 {
                            x_qs[i] = core::arch::x86_64::_mm256_loadu_si256(
                                x_blocks[i].qs.as_ptr() as *const core::arch::x86_64::__m256i,
                            );
                            x_d[i] = x_blocks[i].d;
                        }
                        let mut j = 0;
                        while j + 1 < rows {
                            let w1_r0 = weights1_ptr.add(j * 1728);
                            let w1_r1 = weights1_ptr.add((j + 1) * 1728);
                            let w3_r0 = weights3_ptr.add(j * 1728);
                            let w3_r1 = weights3_ptr.add((j + 1) * 1728);
                            let (w1_0, w1_1) = quants::vec_dot_iq4_nl_96blocks_2rows_avx2(
                                w1_r0, w1_r1, &x_qs, &x_d,
                            );
                            let (w3_0, w3_1) = quants::vec_dot_iq4_nl_96blocks_2rows_avx2(
                                w3_r0, w3_r1, &x_qs, &x_d,
                            );
                            inter[j] = quants::fast_silu(w1_0) * w3_0;
                            inter[j + 1] = quants::fast_silu(w1_1) * w3_1;
                            j += 2;
                        }
                        if j < rows {
                            let w1_r0 = weights1_ptr.add(j * 1728);
                            let w3_r0 = weights3_ptr.add(j * 1728);
                            let w1_0 = quants::vec_dot_iq4_nl_96blocks_avx2(w1_r0, &x_qs, &x_d);
                            let w3_0 = quants::vec_dot_iq4_nl_96blocks_avx2(w3_r0, &x_qs, &x_d);
                            inter[j] = quants::fast_silu(w1_0) * w3_0;
                        }
                    } else {
                        for j in 0..rows {
                            let w1_row_ptr = weights1_ptr.add(j * row_bytes);
                            let w3_row_ptr = weights3_ptr.add(j * row_bytes);
                            if j + 1 < rows {
                                let next_w1 = weights1_ptr.add((j + 1) * row_bytes);
                                let next_w3 = weights3_ptr.add((j + 1) * row_bytes);
                                core::arch::x86_64::_mm_prefetch(
                                    next_w1 as *const i8,
                                    core::arch::x86_64::_MM_HINT_T0,
                                );
                                core::arch::x86_64::_mm_prefetch(
                                    next_w1.add(64) as *const i8,
                                    core::arch::x86_64::_MM_HINT_T0,
                                );
                                core::arch::x86_64::_mm_prefetch(
                                    next_w3 as *const i8,
                                    core::arch::x86_64::_MM_HINT_T0,
                                );
                                core::arch::x86_64::_mm_prefetch(
                                    next_w3.add(64) as *const i8,
                                    core::arch::x86_64::_MM_HINT_T0,
                                );
                            }
                            inter[j] = quants::gate_up_iq4_nl_silu_avx2(
                                w1_row_ptr, w3_row_ptr, x_blocks, nb,
                            );
                        }
                    }
                }
            }
            GemvTask::VocabQ8_0 {
                weight_ptr,
                x_blocks_ptr,
                start_tok,
                vocab_count,
                bytes_per_token,
                suppress_eos,
                history_ptr,
                history_len,
                suppressed_ptr,
                suppressed_len,
                repeat_penalty,
                top_tok_ptr,
                top_score_ptr,
            } => {
                let chunk = (vocab_count + num_workers - 1) / num_workers;
                let worker_start = (start_tok + worker_id * chunk).min(start_tok + vocab_count);
                let worker_end = (start_tok + (worker_id + 1) * chunk).min(start_tok + vocab_count);
                if worker_start >= worker_end {
                    return;
                }
                let num_blocks = bytes_per_token / 34;
                let weight_bytes = std::slice::from_raw_parts(
                    weight_ptr as *const u8,
                    (start_tok + vocab_count) * bytes_per_token,
                );
                let x_blocks =
                    std::slice::from_raw_parts(x_blocks_ptr as *const BlockQ8_0, num_blocks);
                let history = std::slice::from_raw_parts(history_ptr as *const u32, history_len);
                let suppressed = if suppressed_len > 0 {
                    std::slice::from_raw_parts(suppressed_ptr as *const u32, suppressed_len)
                } else {
                    &[]
                };

                let is_skate = num_blocks == 18;
                let is_manta = num_blocks == 28;
                let is_beluga = num_blocks == 48;
                let is_blue = num_blocks == 96;

                // Pin activation vectors in L1 registers/stack for Skate (18 blocks), Manta (28 blocks), Beluga (48 blocks), Blue (96 blocks)
                let mut x_qs_skate = [core::arch::x86_64::_mm256_setzero_si256(); 18];
                let mut x_d_skate = [0.0f32; 18];
                let mut x_qs_manta = [core::arch::x86_64::_mm256_setzero_si256(); 28];
                let mut x_d_manta = [0.0f32; 28];
                let mut x_qs_beluga = [core::arch::x86_64::_mm256_setzero_si256(); 48];
                let mut x_d_beluga = [0.0f32; 48];
                let mut x_qs_blue = [core::arch::x86_64::_mm256_setzero_si256(); 96];
                let mut x_d_blue = [0.0f32; 96];
                if is_skate {
                    for i in 0..18 {
                        x_qs_skate[i] = core::arch::x86_64::_mm256_loadu_si256(
                            x_blocks[i].qs.as_ptr() as *const core::arch::x86_64::__m256i,
                        );
                        x_d_skate[i] = x_blocks[i].d;
                    }
                } else if is_manta {
                    for i in 0..28 {
                        x_qs_manta[i] = core::arch::x86_64::_mm256_loadu_si256(
                            x_blocks[i].qs.as_ptr() as *const core::arch::x86_64::__m256i,
                        );
                        x_d_manta[i] = x_blocks[i].d;
                    }
                } else if is_beluga {
                    for i in 0..48 {
                        x_qs_beluga[i] = core::arch::x86_64::_mm256_loadu_si256(
                            x_blocks[i].qs.as_ptr() as *const core::arch::x86_64::__m256i,
                        );
                        x_d_beluga[i] = x_blocks[i].d;
                    }
                } else if is_blue {
                    for i in 0..96 {
                        x_qs_blue[i] = core::arch::x86_64::_mm256_loadu_si256(
                            x_blocks[i].qs.as_ptr() as *const core::arch::x86_64::__m256i,
                        );
                        x_d_blue[i] = x_blocks[i].d;
                    }
                }

                let recent_slice = history;

                let mut best_tok = worker_start as u32;
                let mut best_score = f32::NEG_INFINITY;
                let pen = repeat_penalty.max(1.0);

                if is_manta {
                    let mut tok_id = worker_start as u32;
                    let end_id = worker_end as u32;
                    while tok_id + 1 < end_id {
                        let tok0 = tok_id;
                        let tok1 = tok_id + 1;
                        let skip0 = (suppress_eos && (tok0 == 151645 || tok0 == 151643))
                            || (!suppressed.is_empty() && suppressed.contains(&tok0));
                        let skip1 = (suppress_eos && (tok1 == 151645 || tok1 == 151643))
                            || (!suppressed.is_empty() && suppressed.contains(&tok1));
                        let r0_ptr = weight_bytes.as_ptr().add((tok0 as usize) * 952);
                        let r1_ptr = weight_bytes.as_ptr().add((tok1 as usize) * 952);
                        let (val0, val1) = quants::vec_dot_q8_0_28blocks_2rows_avx2(
                            r0_ptr,
                            r1_ptr,
                            &x_qs_manta,
                            &x_d_manta,
                        );

                        if !skip0 && val0 > best_score {
                            let mut score = val0;
                            score =
                                crate::decoding::repetition_score(score, tok0, recent_slice, pen);
                            if score > best_score {
                                best_score = score;
                                best_tok = tok0;
                            }
                        }
                        if !skip1 && val1 > best_score {
                            let mut score = val1;
                            score =
                                crate::decoding::repetition_score(score, tok1, recent_slice, pen);
                            if score > best_score {
                                best_score = score;
                                best_tok = tok1;
                            }
                        }
                        tok_id += 2;
                    }
                    if tok_id < end_id {
                        let tok0 = tok_id;
                        if !((suppress_eos && (tok0 == 151645 || tok0 == 151643))
                            || (!suppressed.is_empty() && suppressed.contains(&tok0)))
                        {
                            let r0_ptr = weight_bytes.as_ptr().add((tok0 as usize) * 952);
                            let val0 =
                                quants::vec_dot_q8_0_28blocks_avx2(r0_ptr, &x_qs_manta, &x_d_manta);
                            if val0 > best_score {
                                let mut score = val0;
                                score = crate::decoding::repetition_score(
                                    score,
                                    tok0,
                                    recent_slice,
                                    pen,
                                );
                                if score > best_score {
                                    best_score = score;
                                    best_tok = tok0;
                                }
                            }
                        }
                    }
                } else if is_beluga {
                    let mut tok_id = worker_start as u32;
                    let end_id = worker_end as u32;
                    while tok_id + 1 < end_id {
                        let tok0 = tok_id;
                        let tok1 = tok_id + 1;
                        let skip0 = (suppress_eos && (tok0 == 151645 || tok0 == 151643))
                            || (!suppressed.is_empty() && suppressed.contains(&tok0));
                        let skip1 = (suppress_eos && (tok1 == 151645 || tok1 == 151643))
                            || (!suppressed.is_empty() && suppressed.contains(&tok1));
                        let r0_ptr = weight_bytes.as_ptr().add((tok0 as usize) * 1632);
                        let r1_ptr = weight_bytes.as_ptr().add((tok1 as usize) * 1632);
                        let (val0, val1) = quants::vec_dot_q8_0_48blocks_2rows_avx2(
                            r0_ptr,
                            r1_ptr,
                            &x_qs_beluga,
                            &x_d_beluga,
                        );

                        if !skip0 && val0 > best_score {
                            let mut score = val0;
                            score =
                                crate::decoding::repetition_score(score, tok0, recent_slice, pen);
                            if score > best_score {
                                best_score = score;
                                best_tok = tok0;
                            }
                        }
                        if !skip1 && val1 > best_score {
                            let mut score = val1;
                            score =
                                crate::decoding::repetition_score(score, tok1, recent_slice, pen);
                            if score > best_score {
                                best_score = score;
                                best_tok = tok1;
                            }
                        }
                        tok_id += 2;
                    }
                    if tok_id < end_id {
                        let tok0 = tok_id;
                        if !((suppress_eos && (tok0 == 151645 || tok0 == 151643))
                            || (!suppressed.is_empty() && suppressed.contains(&tok0)))
                        {
                            let r0_ptr = weight_bytes.as_ptr().add((tok0 as usize) * 1632);
                            let val0 = quants::vec_dot_q8_0_48blocks_avx2(
                                r0_ptr,
                                &x_qs_beluga,
                                &x_d_beluga,
                            );
                            if val0 > best_score {
                                let mut score = val0;
                                score = crate::decoding::repetition_score(
                                    score,
                                    tok0,
                                    recent_slice,
                                    pen,
                                );
                                if score > best_score {
                                    best_score = score;
                                    best_tok = tok0;
                                }
                            }
                        }
                    }
                } else if is_blue {
                    let mut tok_id = worker_start as u32;
                    let end_id = worker_end as u32;
                    while tok_id + 1 < end_id {
                        let tok0 = tok_id;
                        let tok1 = tok_id + 1;
                        let skip0 = (suppress_eos
                            && (tok0 == 0
                                || tok0 == 1
                                || tok0 == 2
                                || tok0 == 32000
                                || tok0 == 32007))
                            || (!suppressed.is_empty() && suppressed.contains(&tok0));
                        let skip1 = (suppress_eos
                            && (tok1 == 0
                                || tok1 == 1
                                || tok1 == 2
                                || tok1 == 32000
                                || tok1 == 32007))
                            || (!suppressed.is_empty() && suppressed.contains(&tok1));
                        let r0_ptr = weight_bytes.as_ptr().add((tok0 as usize) * 3264);
                        let r1_ptr = weight_bytes.as_ptr().add((tok1 as usize) * 3264);
                        let (val0, val1) = quants::vec_dot_q8_0_96blocks_2rows_avx2(
                            r0_ptr, r1_ptr, &x_qs_blue, &x_d_blue,
                        );
                        if !skip0 && val0 > best_score {
                            let mut score = val0;
                            score =
                                crate::decoding::repetition_score(score, tok0, recent_slice, pen);
                            if score > best_score {
                                best_score = score;
                                best_tok = tok0;
                            }
                        }
                        if !skip1 && val1 > best_score {
                            let mut score = val1;
                            score =
                                crate::decoding::repetition_score(score, tok1, recent_slice, pen);
                            if score > best_score {
                                best_score = score;
                                best_tok = tok1;
                            }
                        }
                        tok_id += 2;
                    }
                    if tok_id < end_id {
                        let tok0 = tok_id;
                        if !((suppress_eos
                            && (tok0 == 0
                                || tok0 == 1
                                || tok0 == 2
                                || tok0 == 32000
                                || tok0 == 32007))
                            || (!suppressed.is_empty() && suppressed.contains(&tok0)))
                        {
                            let r0_ptr = weight_bytes.as_ptr().add((tok0 as usize) * 3264);
                            let val0 =
                                quants::vec_dot_q8_0_96blocks_avx2(r0_ptr, &x_qs_blue, &x_d_blue);
                            if val0 > best_score {
                                let mut score = val0;
                                score = crate::decoding::repetition_score(
                                    score,
                                    tok0,
                                    recent_slice,
                                    pen,
                                );
                                if score > best_score {
                                    best_score = score;
                                    best_tok = tok0;
                                }
                            }
                        }
                    }
                } else if is_skate {
                    for tok_id in (worker_start as u32)..(worker_end as u32) {
                        if (suppress_eos && (tok_id == 0 || tok_id == 1 || tok_id == 2))
                            || (!suppressed.is_empty() && suppressed.contains(&tok_id))
                            || tok_id == 3725
                            || tok_id == 47182
                        {
                            continue;
                        }
                        let row_offset = (tok_id as usize) * 612;
                        let row_ptr = weight_bytes.as_ptr().add(row_offset);
                        let val =
                            quants::vec_dot_q8_0_18blocks_avx2(row_ptr, &x_qs_skate, &x_d_skate);
                        if val > best_score {
                            let mut score = val;
                            score =
                                crate::decoding::repetition_score(score, tok_id, recent_slice, pen);
                            if score > best_score {
                                best_score = score;
                                best_tok = tok_id;
                            }
                        }
                    }
                } else {
                    for tok_id in (worker_start as u32)..(worker_end as u32) {
                        if (suppress_eos
                            && (tok_id == 0
                                || tok_id == 1
                                || tok_id == 2
                                || tok_id == 151645
                                || tok_id == 151643))
                            || (!suppressed.is_empty() && suppressed.contains(&tok_id))
                        {
                            continue;
                        }
                        let row_offset = (tok_id as usize) * bytes_per_token;
                        let row_ptr = weight_bytes.as_ptr().add(row_offset);
                        let row_slice = std::slice::from_raw_parts(row_ptr, bytes_per_token);
                        let val = quants::vec_dot_q8_0_q8_0_avx2(row_slice, x_blocks);
                        if val > best_score {
                            let mut score = val;
                            score =
                                crate::decoding::repetition_score(score, tok_id, recent_slice, pen);
                            if score > best_score {
                                best_score = score;
                                best_tok = tok_id;
                            }
                        }
                    }
                }

                let top_toks = std::slice::from_raw_parts_mut(top_tok_ptr as *mut u32, num_workers);
                let top_scores =
                    std::slice::from_raw_parts_mut(top_score_ptr as *mut f32, num_workers);
                top_toks[worker_id] = best_tok;
                top_scores[worker_id] = best_score;
            }
            GemvTask::VocabIq4Nl {
                weight_ptr,
                x_blocks_ptr,
                start_tok,
                vocab_count,
                bytes_per_token,
                suppress_eos,
                history_ptr,
                history_len,
                suppressed_ptr,
                suppressed_len,
                repeat_penalty,
                top_tok_ptr,
                top_score_ptr,
            } => {
                let chunk = (vocab_count + num_workers - 1) / num_workers;
                let worker_start = (start_tok + worker_id * chunk).min(start_tok + vocab_count);
                let worker_end = (start_tok + (worker_id + 1) * chunk).min(start_tok + vocab_count);
                if worker_start >= worker_end {
                    return;
                }
                let num_blocks = bytes_per_token / 18;
                let weight_bytes = std::slice::from_raw_parts(
                    weight_ptr as *const u8,
                    (start_tok + vocab_count) * bytes_per_token,
                );
                let x_blocks =
                    std::slice::from_raw_parts(x_blocks_ptr as *const BlockQ8_0, num_blocks);
                let history = std::slice::from_raw_parts(history_ptr as *const u32, history_len);
                let suppressed = if suppressed_len > 0 {
                    std::slice::from_raw_parts(suppressed_ptr as *const u32, suppressed_len)
                } else {
                    &[]
                };

                let is_manta = num_blocks == 28;
                let is_beluga = num_blocks == 48;
                let is_blue = num_blocks == 96;

                let mut x_qs_manta = [core::arch::x86_64::_mm256_setzero_si256(); 28];
                let mut x_d_manta = [0.0f32; 28];
                let mut x_qs_beluga = [core::arch::x86_64::_mm256_setzero_si256(); 48];
                let mut x_d_beluga = [0.0f32; 48];
                let mut x_qs_blue_hi = [core::arch::x86_64::_mm256_setzero_si256(); 48];
                let mut x_d_blue_hi = [0.0f32; 48];

                if is_manta {
                    for i in 0..28 {
                        x_qs_manta[i] = core::arch::x86_64::_mm256_loadu_si256(
                            x_blocks[i].qs.as_ptr() as *const core::arch::x86_64::__m256i,
                        );
                        x_d_manta[i] = x_blocks[i].d;
                    }
                } else if is_beluga {
                    for i in 0..48 {
                        x_qs_beluga[i] = core::arch::x86_64::_mm256_loadu_si256(
                            x_blocks[i].qs.as_ptr() as *const core::arch::x86_64::__m256i,
                        );
                        x_d_beluga[i] = x_blocks[i].d;
                    }
                } else if is_blue {
                    for i in 0..48 {
                        x_qs_beluga[i] = core::arch::x86_64::_mm256_loadu_si256(
                            x_blocks[i].qs.as_ptr() as *const core::arch::x86_64::__m256i,
                        );
                        x_d_beluga[i] = x_blocks[i].d;
                        x_qs_blue_hi[i] = core::arch::x86_64::_mm256_loadu_si256(
                            x_blocks[i + 48].qs.as_ptr() as *const core::arch::x86_64::__m256i,
                        );
                        x_d_blue_hi[i] = x_blocks[i + 48].d;
                    }
                }

                let recent_slice = history;

                let mut best_tok = worker_start as u32;
                let mut best_score = f32::NEG_INFINITY;
                let pen = repeat_penalty.max(1.0);

                if is_manta {
                    let mut tok_id = worker_start as u32;
                    let end_id = worker_end as u32;
                    while tok_id + 1 < end_id {
                        let tok0 = tok_id;
                        let tok1 = tok_id + 1;
                        let skip0 = (suppress_eos && (tok0 == 151645 || tok0 == 151643))
                            || (!suppressed.is_empty() && suppressed.contains(&tok0));
                        let skip1 = (suppress_eos && (tok1 == 151645 || tok1 == 151643))
                            || (!suppressed.is_empty() && suppressed.contains(&tok1));
                        let r0_ptr = weight_bytes.as_ptr().add((tok0 as usize) * 504);
                        let r1_ptr = weight_bytes.as_ptr().add((tok1 as usize) * 504);
                        let (val0, val1) = quants::vec_dot_iq4_nl_28blocks_2rows_avx2(
                            r0_ptr,
                            r1_ptr,
                            &x_qs_manta,
                            &x_d_manta,
                        );

                        if !skip0 && val0 > best_score {
                            let mut score = val0;
                            score =
                                crate::decoding::repetition_score(score, tok0, recent_slice, pen);
                            if score > best_score {
                                best_score = score;
                                best_tok = tok0;
                            }
                        }
                        if !skip1 && val1 > best_score {
                            let mut score = val1;
                            score =
                                crate::decoding::repetition_score(score, tok1, recent_slice, pen);
                            if score > best_score {
                                best_score = score;
                                best_tok = tok1;
                            }
                        }
                        tok_id += 2;
                    }
                    if tok_id < end_id {
                        let tok0 = tok_id;
                        if !((suppress_eos && (tok0 == 151645 || tok0 == 151643))
                            || (!suppressed.is_empty() && suppressed.contains(&tok0)))
                        {
                            let r0_ptr = weight_bytes.as_ptr().add((tok0 as usize) * 504);
                            let val0 = quants::vec_dot_iq4_nl_28blocks_avx2(
                                r0_ptr,
                                &x_qs_manta,
                                &x_d_manta,
                            );
                            if val0 > best_score {
                                let mut score = val0;
                                score = crate::decoding::repetition_score(
                                    score,
                                    tok0,
                                    recent_slice,
                                    pen,
                                );
                                if score > best_score {
                                    best_score = score;
                                    best_tok = tok0;
                                }
                            }
                        }
                    }
                } else if is_beluga {
                    let mut tok_id = worker_start as u32;
                    let end_id = worker_end as u32;
                    while tok_id + 1 < end_id {
                        let tok0 = tok_id;
                        let tok1 = tok_id + 1;
                        let skip0 = (suppress_eos && (tok0 == 151645 || tok0 == 151643))
                            || (!suppressed.is_empty() && suppressed.contains(&tok0));
                        let skip1 = (suppress_eos && (tok1 == 151645 || tok1 == 151643))
                            || (!suppressed.is_empty() && suppressed.contains(&tok1));
                        let r0_ptr = weight_bytes.as_ptr().add((tok0 as usize) * 864);
                        let r1_ptr = weight_bytes.as_ptr().add((tok1 as usize) * 864);
                        let (val0, val1) = quants::vec_dot_iq4_nl_48blocks_2rows_avx2(
                            r0_ptr,
                            r1_ptr,
                            &x_qs_beluga,
                            &x_d_beluga,
                        );

                        if !skip0 && val0 > best_score {
                            let mut score = val0;
                            score =
                                crate::decoding::repetition_score(score, tok0, recent_slice, pen);
                            if score > best_score {
                                best_score = score;
                                best_tok = tok0;
                            }
                        }
                        if !skip1 && val1 > best_score {
                            let mut score = val1;
                            score =
                                crate::decoding::repetition_score(score, tok1, recent_slice, pen);
                            if score > best_score {
                                best_score = score;
                                best_tok = tok1;
                            }
                        }
                        tok_id += 2;
                    }
                    if tok_id < end_id {
                        let tok0 = tok_id;
                        if !((suppress_eos && (tok0 == 151645 || tok0 == 151643))
                            || (!suppressed.is_empty() && suppressed.contains(&tok0)))
                        {
                            let r0_ptr = weight_bytes.as_ptr().add((tok0 as usize) * 864);
                            let val0 = quants::vec_dot_iq4_nl_48blocks_avx2(
                                r0_ptr,
                                &x_qs_beluga,
                                &x_d_beluga,
                            );
                            if val0 > best_score {
                                let mut score = val0;
                                score = crate::decoding::repetition_score(
                                    score,
                                    tok0,
                                    recent_slice,
                                    pen,
                                );
                                if score > best_score {
                                    best_score = score;
                                    best_tok = tok0;
                                }
                            }
                        }
                    }
                } else if is_blue {
                    let mut tok_id = worker_start as u32;
                    let end_id = worker_end as u32;
                    while tok_id + 1 < end_id {
                        let tok0 = tok_id;
                        let tok1 = tok_id + 1;
                        let skip0 = (suppress_eos
                            && (tok0 == 0
                                || tok0 == 1
                                || tok0 == 2
                                || tok0 == 32000
                                || tok0 == 32007))
                            || (!suppressed.is_empty() && suppressed.contains(&tok0));
                        let skip1 = (suppress_eos
                            && (tok1 == 0
                                || tok1 == 1
                                || tok1 == 2
                                || tok1 == 32000
                                || tok1 == 32007))
                            || (!suppressed.is_empty() && suppressed.contains(&tok1));
                        let r0_ptr = weight_bytes.as_ptr().add((tok0 as usize) * 1728);
                        let r1_ptr = weight_bytes.as_ptr().add((tok1 as usize) * 1728);
                        let (lo0, lo1) = quants::vec_dot_iq4_nl_48blocks_2rows_avx2(
                            r0_ptr,
                            r1_ptr,
                            &x_qs_beluga,
                            &x_d_beluga,
                        );
                        let (hi0, hi1) = quants::vec_dot_iq4_nl_48blocks_2rows_avx2(
                            r0_ptr.add(864),
                            r1_ptr.add(864),
                            &x_qs_blue_hi,
                            &x_d_blue_hi,
                        );
                        let val0 = lo0 + hi0;
                        let val1 = lo1 + hi1;

                        if !skip0 && val0 > best_score {
                            let mut score = val0;
                            score =
                                crate::decoding::repetition_score(score, tok0, recent_slice, pen);
                            if score > best_score {
                                best_score = score;
                                best_tok = tok0;
                            }
                        }
                        if !skip1 && val1 > best_score {
                            let mut score = val1;
                            score =
                                crate::decoding::repetition_score(score, tok1, recent_slice, pen);
                            if score > best_score {
                                best_score = score;
                                best_tok = tok1;
                            }
                        }
                        tok_id += 2;
                    }
                    if tok_id < end_id {
                        let tok0 = tok_id;
                        if !((suppress_eos
                            && (tok0 == 0
                                || tok0 == 1
                                || tok0 == 2
                                || tok0 == 32000
                                || tok0 == 32007))
                            || (!suppressed.is_empty() && suppressed.contains(&tok0)))
                        {
                            let r0_ptr = weight_bytes.as_ptr().add((tok0 as usize) * 1728);
                            let val0 = quants::vec_dot_iq4_nl_48blocks_avx2(
                                r0_ptr,
                                &x_qs_beluga,
                                &x_d_beluga,
                            ) + quants::vec_dot_iq4_nl_48blocks_avx2(
                                r0_ptr.add(864),
                                &x_qs_blue_hi,
                                &x_d_blue_hi,
                            );
                            if val0 > best_score {
                                let mut score = val0;
                                score = crate::decoding::repetition_score(
                                    score,
                                    tok0,
                                    recent_slice,
                                    pen,
                                );
                                if score > best_score {
                                    best_score = score;
                                    best_tok = tok0;
                                }
                            }
                        }
                    }
                } else {
                    for tok_id in (worker_start as u32)..(worker_end as u32) {
                        if (suppress_eos
                            && (tok_id == 0
                                || tok_id == 1
                                || tok_id == 2
                                || tok_id == 151645
                                || tok_id == 151643))
                            || (!suppressed.is_empty() && suppressed.contains(&tok_id))
                        {
                            continue;
                        }
                        let row_offset = (tok_id as usize) * bytes_per_token;
                        let row_ptr = weight_bytes.as_ptr().add(row_offset);
                        let row_slice = std::slice::from_raw_parts(row_ptr, bytes_per_token);
                        let val = quants::vec_dot_iq4_nl_q8_0_avx2(row_slice, x_blocks);
                        if val > best_score {
                            let mut score = val;
                            score =
                                crate::decoding::repetition_score(score, tok_id, recent_slice, pen);
                            if score > best_score {
                                best_score = score;
                                best_tok = tok_id;
                            }
                        }
                    }
                }

                let top_toks = std::slice::from_raw_parts_mut(top_tok_ptr as *mut u32, num_workers);
                let top_scores =
                    std::slice::from_raw_parts_mut(top_score_ptr as *mut f32, num_workers);
                top_toks[worker_id] = best_tok;
                top_scores[worker_id] = best_score;
            }
            GemvTask::GateUpIq3Xxs {
                inter_out_ptr,
                w1_ptr,
                w3_ptr,
                x_q8_k_ptr,
                n_rows,
                n_cols,
            } => {
                let (start_r, end_r) = worker_bounds(n_rows, worker_id, num_workers);
                let rows = end_r - start_r;
                if rows == 0 {
                    return;
                }
                let nb = (n_cols + 255) / 256;
                let row_bytes = nb * 98;
                let x_q8_k = x_q8_k_ptr as *const BlockQ8_K;
                let inter_base = (inter_out_ptr as *mut f32).add(start_r);

                for j in 0..rows {
                    let r = start_r + j;
                    let w1_row_ptr = (w1_ptr as *const u8).add(r * row_bytes);
                    let w3_row_ptr = (w3_ptr as *const u8).add(r * row_bytes);
                    let (w1_val, w3_val) = quants::vec_dot_iq3_xxs_q8_k_2rows_avx2_ptr(
                        w1_row_ptr, w3_row_ptr, x_q8_k, nb,
                    );
                    *inter_base.add(j) = quants::fast_silu(w1_val) * w3_val;
                }
            }
            GemvTask::GateUpIq3Xxs2Tokens {
                inter0_out_ptr,
                inter1_out_ptr,
                w1_ptr,
                w3_ptr,
                x0_q8_k_ptr,
                x1_q8_k_ptr,
                n_rows,
                n_cols,
            } => {
                let (start_r, end_r) = worker_bounds(n_rows, worker_id, num_workers);
                let rows = end_r - start_r;
                if rows == 0 {
                    return;
                }
                let nb = (n_cols + 255) / 256;
                let row_bytes = nb * 98;
                let x0_q8_k = x0_q8_k_ptr as *const BlockQ8_K;
                let x1_q8_k = x1_q8_k_ptr as *const BlockQ8_K;
                let inter0_base = (inter0_out_ptr as *mut f32).add(start_r);
                let inter1_base = (inter1_out_ptr as *mut f32).add(start_r);

                for j in 0..rows {
                    let r = start_r + j;
                    let w1_row_ptr = (w1_ptr as *const u8).add(r * row_bytes);
                    let w3_row_ptr = (w3_ptr as *const u8).add(r * row_bytes);
                    let (w1_0, w1_1, w3_0, w3_1) =
                        quants::vec_dot_iq3_xxs_q8_k_2rows_2tokens_avx2_ptr(
                            w1_row_ptr, w3_row_ptr, x0_q8_k, x1_q8_k, nb,
                        );
                    *inter0_base.add(j) = quants::fast_silu(w1_0) * w3_0;
                    *inter1_base.add(j) = quants::fast_silu(w1_1) * w3_1;
                }
            }
            GemvTask::GateUpIq3Xxs3Tokens {
                inter0_out_ptr,
                inter1_out_ptr,
                inter2_out_ptr,
                w1_ptr,
                w3_ptr,
                x0_q8_k_ptr,
                x1_q8_k_ptr,
                x2_q8_k_ptr,
                n_rows,
                n_cols,
            } => {
                let (start_r, end_r) = worker_bounds(n_rows, worker_id, num_workers);
                let rows = end_r - start_r;
                if rows == 0 {
                    return;
                }
                let nb = (n_cols + 255) / 256;
                let row_bytes = nb * 98;
                let x0_q8_k = x0_q8_k_ptr as *const BlockQ8_K;
                let x1_q8_k = x1_q8_k_ptr as *const BlockQ8_K;
                let x2_q8_k = x2_q8_k_ptr as *const BlockQ8_K;
                let inter0_base = (inter0_out_ptr as *mut f32).add(start_r);
                let inter1_base = (inter1_out_ptr as *mut f32).add(start_r);
                let inter2_base = (inter2_out_ptr as *mut f32).add(start_r);

                for j in 0..rows {
                    let r = start_r + j;
                    let w1_row_ptr = (w1_ptr as *const u8).add(r * row_bytes);
                    let w3_row_ptr = (w3_ptr as *const u8).add(r * row_bytes);
                    let (w1_0, w1_1, w1_2) = quants::vec_dot_iq3_xxs_q8_k_3tokens_avx2_ptr(
                        w1_row_ptr, x0_q8_k, x1_q8_k, x2_q8_k, nb,
                    );
                    let (w3_0, w3_1, w3_2) = quants::vec_dot_iq3_xxs_q8_k_3tokens_avx2_ptr(
                        w3_row_ptr, x0_q8_k, x1_q8_k, x2_q8_k, nb,
                    );
                    *inter0_base.add(j) = quants::fast_silu(w1_0) * w3_0;
                    *inter1_base.add(j) = quants::fast_silu(w1_1) * w3_1;
                    *inter2_base.add(j) = quants::fast_silu(w1_2) * w3_2;
                }
            }
            GemvTask::Iq3Xxs {
                out_ptr,
                weight_ptr,
                x_q8_k_ptr,
                n_rows,
                n_cols,
            } => {
                let (start_r, end_r) = worker_bounds(n_rows, worker_id, num_workers);
                let rows = end_r - start_r;
                if rows == 0 {
                    return;
                }
                let row_bytes = (n_cols / 256) * 98;
                let out_slice =
                    std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(start_r), rows);
                let weight_slice = std::slice::from_raw_parts(
                    (weight_ptr as *const u8).add(start_r * row_bytes),
                    rows * row_bytes,
                );
                let x_q8_k = std::slice::from_raw_parts(
                    x_q8_k_ptr as *const BlockQ8_K,
                    (n_cols + 255) / 256,
                );
                quants::gemv_iq3_xxs_prequant(out_slice, weight_slice, x_q8_k, rows, n_cols);
            }
            GemvTask::Iq3Xxs2Tokens {
                out0_ptr,
                out1_ptr,
                weight_ptr,
                x0_q8_k_ptr,
                x1_q8_k_ptr,
                n_rows,
                n_cols,
            } => {
                let (start_r, end_r) = worker_bounds(n_rows, worker_id, num_workers);
                let rows = end_r - start_r;
                if rows == 0 {
                    return;
                }
                let nb = (n_cols + 255) / 256;
                let row_bytes = nb * 98;
                let x0_q8_k = x0_q8_k_ptr as *const BlockQ8_K;
                let x1_q8_k = x1_q8_k_ptr as *const BlockQ8_K;
                let out0_base = (out0_ptr as *mut f32).add(start_r);
                let out1_base = (out1_ptr as *mut f32).add(start_r);

                let mut j = 0;
                while j + 1 < rows {
                    let r = start_r + j;
                    let w0_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                    let w1_ptr = w0_ptr.add(row_bytes);
                    let (r0_t0, r0_t1, r1_t0, r1_t1) =
                        quants::vec_dot_iq3_xxs_q8_k_2rows_2tokens_avx2_ptr(
                            w0_ptr, w1_ptr, x0_q8_k, x1_q8_k, nb,
                        );
                    *out0_base.add(j) = r0_t0;
                    *out1_base.add(j) = r0_t1;
                    *out0_base.add(j + 1) = r1_t0;
                    *out1_base.add(j + 1) = r1_t1;
                    j += 2;
                }
                while j < rows {
                    let r = start_r + j;
                    let w_row_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                    let (v0, v1) = quants::vec_dot_iq3_xxs_q8_k_2tokens_avx2_ptr(
                        w_row_ptr, x0_q8_k, x1_q8_k, nb,
                    );
                    *out0_base.add(j) = v0;
                    *out1_base.add(j) = v1;
                    j += 1;
                }
            }
            GemvTask::Iq3Xxs3Tokens {
                out0_ptr,
                out1_ptr,
                out2_ptr,
                weight_ptr,
                x0_q8_k_ptr,
                x1_q8_k_ptr,
                x2_q8_k_ptr,
                n_rows,
                n_cols,
            } => {
                let (start_r, end_r) = worker_bounds(n_rows, worker_id, num_workers);
                let rows = end_r - start_r;
                if rows == 0 {
                    return;
                }
                let nb = (n_cols + 255) / 256;
                let row_bytes = nb * 98;
                let x0_q8_k = x0_q8_k_ptr as *const BlockQ8_K;
                let x1_q8_k = x1_q8_k_ptr as *const BlockQ8_K;
                let x2_q8_k = x2_q8_k_ptr as *const BlockQ8_K;
                let out0_base = (out0_ptr as *mut f32).add(start_r);
                let out1_base = (out1_ptr as *mut f32).add(start_r);
                let out2_base = (out2_ptr as *mut f32).add(start_r);

                for j in 0..rows {
                    let r = start_r + j;
                    let w_row_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                    let (v0, v1, v2) = quants::vec_dot_iq3_xxs_q8_k_3tokens_avx2_ptr(
                        w_row_ptr, x0_q8_k, x1_q8_k, x2_q8_k, nb,
                    );
                    *out0_base.add(j) = v0;
                    *out1_base.add(j) = v1;
                    *out2_base.add(j) = v2;
                }
            }
            GemvTask::Q8_0 {
                out_ptr,
                weight_ptr,
                x_norm_ptr,
                n_rows,
                n_cols,
            } => {
                let (start_r, end_r) = worker_bounds(n_rows, worker_id, num_workers);
                let rows = end_r - start_r;
                if rows == 0 {
                    return;
                }
                let row_bytes = (n_cols / 32) * 34;
                let out_slice =
                    std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(start_r), rows);
                let weight_slice = std::slice::from_raw_parts(
                    (weight_ptr as *const u8).add(start_r * row_bytes),
                    rows * row_bytes,
                );
                let x_norm = std::slice::from_raw_parts(x_norm_ptr as *const f32, n_cols);
                quants::gemv_q8_0(out_slice, weight_slice, x_norm, rows, n_cols);
            }
            GemvTask::Attention {
                q_ptr,
                k_cache_ptr,
                v_cache_ptr,
                out_ptr,
                seq_len,
                n_head,
                n_kv_head,
                head_dim,
            } => {
                let (start_h, end_h) = worker_bounds(n_head, worker_id, num_workers);
                if start_h >= end_h {
                    return;
                }
                let q = std::slice::from_raw_parts(q_ptr as *const f32, n_head * head_dim);
                let k_cache = std::slice::from_raw_parts(
                    k_cache_ptr as *const f32,
                    seq_len * n_kv_head * head_dim,
                );
                let v_cache = std::slice::from_raw_parts(
                    v_cache_ptr as *const f32,
                    seq_len * n_kv_head * head_dim,
                );
                let out = std::slice::from_raw_parts_mut(out_ptr as *mut f32, n_head * head_dim);

                let mut scores = [0.0f32; 8192];
                let scores_slice = &mut scores[..seq_len];

                let kv_repeats = n_head / n_kv_head;
                let scale = 1.0 / (head_dim as f32).sqrt();
                let kv_stride = n_kv_head * head_dim;
                let head_dim_vec = head_dim / 8;

                for h in start_h..end_h {
                    let kv_h = h / kv_repeats;
                    let q_head_ptr = q.as_ptr().add(h * head_dim);

                    // Preload query vectors in AVX2 registers/stack (head_dim <= 128 -> head_dim_vec <= 16)
                    let num_q_vec = head_dim_vec.min(16);
                    let mut q_vec = [core::arch::x86_64::_mm256_setzero_ps(); 16];
                    for vd in 0..num_q_vec {
                        q_vec[vd] = core::arch::x86_64::_mm256_loadu_ps(q_head_ptr.add(vd * 8));
                    }

                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..seq_len {
                        let k_start = t * kv_stride + kv_h * head_dim;
                        let k_ptr = k_cache.as_ptr().add(k_start);

                        // Lookahead prefetch for k_cache
                        if t + 4 < seq_len {
                            let k_next = (t + 4) * kv_stride + kv_h * head_dim;
                            core::arch::x86_64::_mm_prefetch(
                                k_cache.as_ptr().add(k_next) as *const i8,
                                core::arch::x86_64::_MM_HINT_T0,
                            );
                        }

                        let mut dot_vec = core::arch::x86_64::_mm256_setzero_ps();
                        for vd in 0..num_q_vec {
                            let k_v = core::arch::x86_64::_mm256_loadu_ps(k_ptr.add(vd * 8));
                            dot_vec = core::arch::x86_64::_mm256_fmadd_ps(q_vec[vd], k_v, dot_vec);
                        }

                        let mut res = core::arch::x86_64::_mm256_extractf128_ps(dot_vec, 1);
                        res = core::arch::x86_64::_mm_add_ps(
                            res,
                            core::arch::x86_64::_mm256_castps256_ps128(dot_vec),
                        );
                        res = core::arch::x86_64::_mm_add_ps(
                            res,
                            core::arch::x86_64::_mm_movehl_ps(res, res),
                        );
                        res = core::arch::x86_64::_mm_add_ss(
                            res,
                            core::arch::x86_64::_mm_movehdup_ps(res),
                        );
                        let mut dot = core::arch::x86_64::_mm_cvtss_f32(res);

                        for d in (head_dim_vec * 8)..head_dim {
                            dot += *q_head_ptr.add(d) * *k_ptr.add(d);
                        }

                        let s = dot * scale;
                        scores_slice[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }

                    let mut sum_exp = 0.0f32;
                    for t in 0..seq_len {
                        let w = (scores_slice[t] - max_s).exp();
                        scores_slice[t] = w;
                        sum_exp += w;
                    }
                    let inv_sum = 1.0 / sum_exp;
                    for t in 0..seq_len {
                        scores_slice[t] *= inv_sum;
                    }

                    // Accumulate V in registers / stack without re-loading/storing out_ptr on every token step
                    let mut acc_v = [core::arch::x86_64::_mm256_setzero_ps(); 16];
                    let mut tail_acc = [0.0f32; 8];
                    let tail_start = head_dim_vec * 8;
                    let tail_len = head_dim - tail_start;

                    for t in 0..seq_len {
                        // Lookahead prefetch for v_cache
                        if t + 4 < seq_len {
                            let v_next = (t + 4) * kv_stride + kv_h * head_dim;
                            core::arch::x86_64::_mm_prefetch(
                                v_cache.as_ptr().add(v_next) as *const i8,
                                core::arch::x86_64::_MM_HINT_T0,
                            );
                        }

                        let s = scores_slice[t];
                        let s_vec = core::arch::x86_64::_mm256_set1_ps(s);
                        let v_ptr = v_cache.as_ptr().add(t * kv_stride + kv_h * head_dim);

                        for vd in 0..num_q_vec {
                            let v_v = core::arch::x86_64::_mm256_loadu_ps(v_ptr.add(vd * 8));
                            acc_v[vd] = core::arch::x86_64::_mm256_fmadd_ps(s_vec, v_v, acc_v[vd]);
                        }
                        if tail_len > 0 {
                            for d in 0..tail_len {
                                tail_acc[d] += s * *v_ptr.add(tail_start + d);
                            }
                        }
                    }

                    let out_ptr = out.as_mut_ptr().add(h * head_dim);
                    for vd in 0..num_q_vec {
                        core::arch::x86_64::_mm256_storeu_ps(out_ptr.add(vd * 8), acc_v[vd]);
                    }
                    if tail_len > 0 {
                        for d in 0..tail_len {
                            *out_ptr.add(tail_start + d) = tail_acc[d];
                        }
                    }
                }
            }
            GemvTask::GenericLinear {
                out_ptr,
                weight_ptr,
                x_f32_ptr,
                x_q8_k_ptr,
                x_q8_0_ptr,
                n_rows,
                n_cols,
                dtype,
            } => {
                let chunk = (n_rows + num_workers - 1) / num_workers;
                let start_r = (worker_id * chunk).min(n_rows);
                let end_r = ((worker_id + 1) * chunk).min(n_rows);
                if start_r >= end_r {
                    return;
                }
                let (block_size, type_size) = match dtype {
                    0 => (1, 4),
                    2 => (32, 18),
                    6 => (32, 22),
                    8 => (32, 34),
                    12 => (256, 144),
                    13 => (256, 176),
                    14 => (256, 210),
                    18 => (256, 98),
                    20 => (32, 18),
                    21 => (256, 110),
                    22 => (256, 82),
                    other => panic!("unsupported dtype {other}"),
                };
                let row_bytes = (n_cols / block_size) * type_size;
                let x_f32 = std::slice::from_raw_parts(x_f32_ptr as *const f32, n_cols);
                let out = std::slice::from_raw_parts_mut(out_ptr as *mut f32, n_rows);

                match dtype {
                    12 => {
                        if is_x86_feature_detected!("avx2")
                            && is_x86_feature_detected!("fma")
                            && is_x86_feature_detected!("f16c")
                        {
                            let ys = std::slice::from_raw_parts(
                                x_q8_k_ptr as *const crate::quants::BlockQ8_K,
                                n_cols / 256,
                            );
                            let mut r = start_r;
                            while r + 1 < end_r {
                                let r0 = std::slice::from_raw_parts(
                                    (weight_ptr as *const u8).add(r * row_bytes),
                                    row_bytes,
                                );
                                let r1 = std::slice::from_raw_parts(
                                    (weight_ptr as *const u8).add((r + 1) * row_bytes),
                                    row_bytes,
                                );
                                let (v0, v1) =
                                    crate::quants::vec_dot_q4_k_q8_k_2rows_avx2(r0, r1, ys);
                                out[r] = v0;
                                out[r + 1] = v1;
                                r += 2;
                            }
                            if r < end_r {
                                let r_bytes = std::slice::from_raw_parts(
                                    (weight_ptr as *const u8).add(r * row_bytes),
                                    row_bytes,
                                );
                                out[r] = crate::quants::vec_dot_q4_k_q8_k_avx2(r_bytes, ys);
                            }
                        } else {
                            use candle_core::quantized::k_quants::{BlockQ4K, BlockQ8K, GgmlType};
                            let ys = std::slice::from_raw_parts(
                                x_q8_k_ptr as *const BlockQ8K,
                                n_cols / 256,
                            );
                            for r in start_r..end_r {
                                let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                                let xs = std::slice::from_raw_parts(
                                    r_ptr as *const BlockQ4K,
                                    n_cols / 256,
                                );
                                out[r] = BlockQ4K::vec_dot(n_cols, xs, ys).unwrap_or(0.0);
                            }
                        }
                    }
                    #[cfg(has_zig_kernels)]
                    13 if crate::zig_ffi::zig_simd_supported() => {
                        let nb = n_cols / 256;
                        let ys = x_q8_k_ptr as *const crate::quants::BlockQ8_K;
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            out[r] = crate::zig_ffi::nio_zig_vec_dot_q5_k_q8_k(r_ptr, ys, nb);
                        }
                    }
                    13 => {
                        use candle_core::quantized::k_quants::{BlockQ5K, BlockQ8K, GgmlType};
                        let ys =
                            std::slice::from_raw_parts(x_q8_k_ptr as *const BlockQ8K, n_cols / 256);
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let xs =
                                std::slice::from_raw_parts(r_ptr as *const BlockQ5K, n_cols / 256);
                            out[r] = BlockQ5K::vec_dot(n_cols, xs, ys).unwrap_or(0.0);
                        }
                    }
                    14 => {
                        if is_x86_feature_detected!("avx2")
                            && is_x86_feature_detected!("fma")
                            && is_x86_feature_detected!("f16c")
                        {
                            let ys = std::slice::from_raw_parts(
                                x_q8_k_ptr as *const crate::quants::BlockQ8_K,
                                n_cols / 256,
                            );
                            let mut r = start_r;
                            while r + 1 < end_r {
                                let r0 = std::slice::from_raw_parts(
                                    (weight_ptr as *const u8).add(r * row_bytes),
                                    row_bytes,
                                );
                                let r1 = std::slice::from_raw_parts(
                                    (weight_ptr as *const u8).add((r + 1) * row_bytes),
                                    row_bytes,
                                );
                                let (v0, v1) =
                                    crate::quants::vec_dot_q6_k_q8_k_2rows_avx2(r0, r1, ys);
                                out[r] = v0;
                                out[r + 1] = v1;
                                r += 2;
                            }
                            if r < end_r {
                                let r_bytes = std::slice::from_raw_parts(
                                    (weight_ptr as *const u8).add(r * row_bytes),
                                    row_bytes,
                                );
                                out[r] = crate::quants::vec_dot_q6_k_q8_k_avx2(r_bytes, ys);
                            }
                        } else {
                            use candle_core::quantized::k_quants::{BlockQ6K, BlockQ8K, GgmlType};
                            let ys = std::slice::from_raw_parts(
                                x_q8_k_ptr as *const BlockQ8K,
                                n_cols / 256,
                            );
                            for r in start_r..end_r {
                                let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                                let xs = std::slice::from_raw_parts(
                                    r_ptr as *const BlockQ6K,
                                    n_cols / 256,
                                );
                                out[r] = BlockQ6K::vec_dot(n_cols, xs, ys).unwrap_or(0.0);
                            }
                        }
                    }
                    21 => {
                        let mut dequant_buf = vec![0.0f32; n_cols];
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                            quants::dequantize_row_iq3_s(row_slice, &mut dequant_buf);
                            out[r] = quants::dot_f32(&dequant_buf, x_f32);
                        }
                    }
                    22 => {
                        let mut dequant_buf = vec![0.0f32; n_cols];
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                            quants::dequantize_row_iq2_s(row_slice, &mut dequant_buf);
                            out[r] = quants::dot_f32(&dequant_buf, x_f32);
                        }
                    }
                    18 => {
                        let x_q8_k = std::slice::from_raw_parts(
                            x_q8_k_ptr as *const quants::BlockQ8_K,
                            n_cols / 256,
                        );
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                            out[r] = quants::vec_dot_iq3_xxs_q8_k_avx2(row_slice, x_q8_k);
                        }
                    }
                    2 => {
                        let mut dequant_buf = vec![0.0f32; n_cols];
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                            quants::dequantize_row_q4_0(row_slice, &mut dequant_buf);
                            out[r] = quants::dot_f32(&dequant_buf, x_f32);
                        }
                    }
                    6 => {
                        #[cfg(target_arch = "x86_64")]
                        if x_q8_0_ptr != 0 {
                            let x_q8_0 = std::slice::from_raw_parts(
                                x_q8_0_ptr as *const quants::BlockQ8_0,
                                n_cols / 32,
                            );
                            let mut r = start_r;
                            while r + 1 < end_r {
                                let r0_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                                let r1_ptr = (weight_ptr as *const u8).add((r + 1) * row_bytes);
                                let (v0, v1) =
                                    quants::vec_dot_q5_0_q8_0_2rows_avx2(r0_ptr, r1_ptr, x_q8_0);
                                out[r] = v0;
                                out[r + 1] = v1;
                                r += 2;
                            }
                            if r < end_r {
                                let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                                out[r] = quants::vec_dot_q5_0_q8_0_avx2(r_ptr, x_q8_0);
                            }
                        } else {
                            let mut dequant_buf = vec![0.0f32; n_cols];
                            for r in start_r..end_r {
                                let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                                let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                                quants::dequantize_row_q5_0(row_slice, &mut dequant_buf);
                                out[r] = quants::dot_f32(&dequant_buf, x_f32);
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            let mut dequant_buf = vec![0.0f32; n_cols];
                            for r in start_r..end_r {
                                let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                                let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                                quants::dequantize_row_q5_0(row_slice, &mut dequant_buf);
                                out[r] = quants::dot_f32(&dequant_buf, x_f32);
                            }
                        }
                    }
                    8 => {
                        let mut dequant_buf = vec![0.0f32; n_cols];
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                            quants::dequantize_row_q8_0(row_slice, &mut dequant_buf);
                            out[r] = quants::dot_f32(&dequant_buf, x_f32);
                        }
                    }
                    20 => {
                        let mut dequant_buf = vec![0.0f32; n_cols];
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                            quants::dequantize_row_iq4_nl(row_slice, &mut dequant_buf);
                            out[r] = quants::dot_f32(&dequant_buf, x_f32);
                        }
                    }
                    _ => panic!("unhandled generic linear dtype {dtype}"),
                }
            }
            GemvTask::GenericLinear2Tokens {
                out0_ptr,
                out1_ptr,
                weight_ptr,
                x0_f32_ptr,
                x1_f32_ptr,
                x0_q8_k_ptr,
                x1_q8_k_ptr,
                x0_q8_0_ptr,
                x1_q8_0_ptr,
                n_rows,
                n_cols,
                dtype,
            } => {
                let chunk = (n_rows + num_workers - 1) / num_workers;
                let start_r = (worker_id * chunk).min(n_rows);
                let end_r = ((worker_id + 1) * chunk).min(n_rows);
                if start_r >= end_r {
                    return;
                }
                let (block_size, type_size) = match dtype {
                    0 => (1, 4),
                    2 => (32, 18),
                    6 => (32, 22),
                    8 => (32, 34),
                    12 => (256, 144),
                    13 => (256, 176),
                    14 => (256, 210),
                    18 => (256, 98),
                    20 => (32, 18),
                    21 => (256, 110),
                    22 => (256, 82),
                    other => panic!("unsupported dtype {other}"),
                };
                let row_bytes = (n_cols / block_size) * type_size;
                let x0_f32 = std::slice::from_raw_parts(x0_f32_ptr as *const f32, n_cols);
                let x1_f32 = std::slice::from_raw_parts(x1_f32_ptr as *const f32, n_cols);
                let out0 = std::slice::from_raw_parts_mut(out0_ptr as *mut f32, n_rows);
                let out1 = std::slice::from_raw_parts_mut(out1_ptr as *mut f32, n_rows);

                match dtype {
                    12 => {
                        if is_x86_feature_detected!("avx2")
                            && is_x86_feature_detected!("fma")
                            && is_x86_feature_detected!("f16c")
                        {
                            let ys0 = std::slice::from_raw_parts(
                                x0_q8_k_ptr as *const crate::quants::BlockQ8_K,
                                n_cols / 256,
                            );
                            let ys1 = std::slice::from_raw_parts(
                                x1_q8_k_ptr as *const crate::quants::BlockQ8_K,
                                n_cols / 256,
                            );
                            for r in start_r..end_r {
                                let r_bytes = std::slice::from_raw_parts(
                                    (weight_ptr as *const u8).add(r * row_bytes),
                                    row_bytes,
                                );
                                let (v0, v1) = crate::quants::vec_dot_q4_k_q8_k_2tokens_avx2(
                                    r_bytes, ys0, ys1,
                                );
                                out0[r] = v0;
                                out1[r] = v1;
                            }
                        } else {
                            use candle_core::quantized::k_quants::{BlockQ4K, BlockQ8K, GgmlType};
                            let ys0 = std::slice::from_raw_parts(
                                x0_q8_k_ptr as *const BlockQ8K,
                                n_cols / 256,
                            );
                            let ys1 = std::slice::from_raw_parts(
                                x1_q8_k_ptr as *const BlockQ8K,
                                n_cols / 256,
                            );
                            for r in start_r..end_r {
                                let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                                let xs = std::slice::from_raw_parts(
                                    r_ptr as *const BlockQ4K,
                                    n_cols / 256,
                                );
                                out0[r] = BlockQ4K::vec_dot(n_cols, xs, ys0).unwrap_or(0.0);
                                out1[r] = BlockQ4K::vec_dot(n_cols, xs, ys1).unwrap_or(0.0);
                            }
                        }
                    }
                    #[cfg(has_zig_kernels)]
                    13 if crate::zig_ffi::zig_simd_supported() => {
                        let nb = n_cols / 256;
                        let ys0 = x0_q8_k_ptr as *const crate::quants::BlockQ8_K;
                        let ys1 = x1_q8_k_ptr as *const crate::quants::BlockQ8_K;
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let (mut v0, mut v1) = (0.0f32, 0.0f32);
                            crate::zig_ffi::nio_zig_vec_dot_q5_k_q8_k_2tok(
                                r_ptr, ys0, ys1, nb, &mut v0, &mut v1,
                            );
                            out0[r] = v0;
                            out1[r] = v1;
                        }
                    }
                    13 => {
                        use candle_core::quantized::k_quants::{BlockQ5K, BlockQ8K, GgmlType};
                        let ys0 = std::slice::from_raw_parts(
                            x0_q8_k_ptr as *const BlockQ8K,
                            n_cols / 256,
                        );
                        let ys1 = std::slice::from_raw_parts(
                            x1_q8_k_ptr as *const BlockQ8K,
                            n_cols / 256,
                        );
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let xs =
                                std::slice::from_raw_parts(r_ptr as *const BlockQ5K, n_cols / 256);
                            out0[r] = BlockQ5K::vec_dot(n_cols, xs, ys0).unwrap_or(0.0);
                            out1[r] = BlockQ5K::vec_dot(n_cols, xs, ys1).unwrap_or(0.0);
                        }
                    }
                    14 => {
                        if is_x86_feature_detected!("avx2")
                            && is_x86_feature_detected!("fma")
                            && is_x86_feature_detected!("f16c")
                        {
                            let ys0 = std::slice::from_raw_parts(
                                x0_q8_k_ptr as *const crate::quants::BlockQ8_K,
                                n_cols / 256,
                            );
                            let ys1 = std::slice::from_raw_parts(
                                x1_q8_k_ptr as *const crate::quants::BlockQ8_K,
                                n_cols / 256,
                            );
                            for r in start_r..end_r {
                                let r_bytes = std::slice::from_raw_parts(
                                    (weight_ptr as *const u8).add(r * row_bytes),
                                    row_bytes,
                                );
                                let (v0, v1) = crate::quants::vec_dot_q6_k_q8_k_2tokens_avx2(
                                    r_bytes, ys0, ys1,
                                );
                                out0[r] = v0;
                                out1[r] = v1;
                            }
                        } else {
                            use candle_core::quantized::k_quants::{BlockQ6K, BlockQ8K, GgmlType};
                            let ys0 = std::slice::from_raw_parts(
                                x0_q8_k_ptr as *const BlockQ8K,
                                n_cols / 256,
                            );
                            let ys1 = std::slice::from_raw_parts(
                                x1_q8_k_ptr as *const BlockQ8K,
                                n_cols / 256,
                            );
                            for r in start_r..end_r {
                                let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                                let xs = std::slice::from_raw_parts(
                                    r_ptr as *const BlockQ6K,
                                    n_cols / 256,
                                );
                                out0[r] = BlockQ6K::vec_dot(n_cols, xs, ys0).unwrap_or(0.0);
                                out1[r] = BlockQ6K::vec_dot(n_cols, xs, ys1).unwrap_or(0.0);
                            }
                        }
                    }
                    21 => {
                        let mut dequant_buf = vec![0.0f32; n_cols];
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                            quants::dequantize_row_iq3_s(row_slice, &mut dequant_buf);
                            out0[r] = quants::dot_f32(&dequant_buf, x0_f32);
                            out1[r] = quants::dot_f32(&dequant_buf, x1_f32);
                        }
                    }
                    22 => {
                        let mut dequant_buf = vec![0.0f32; n_cols];
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                            quants::dequantize_row_iq2_s(row_slice, &mut dequant_buf);
                            out0[r] = quants::dot_f32(&dequant_buf, x0_f32);
                            out1[r] = quants::dot_f32(&dequant_buf, x1_f32);
                        }
                    }
                    18 => {
                        let nb = n_cols / 256;
                        let x0_q8_k = x0_q8_k_ptr as *const quants::BlockQ8_K;
                        let x1_q8_k = x1_q8_k_ptr as *const quants::BlockQ8_K;
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let (v0, v1) = quants::vec_dot_iq3_xxs_q8_k_2tokens_avx2_ptr(
                                r_ptr, x0_q8_k, x1_q8_k, nb,
                            );
                            out0[r] = v0;
                            out1[r] = v1;
                        }
                    }
                    6 => {
                        #[cfg(target_arch = "x86_64")]
                        if x0_q8_0_ptr != 0 && x1_q8_0_ptr != 0 {
                            let x0_q8_0 = std::slice::from_raw_parts(
                                x0_q8_0_ptr as *const quants::BlockQ8_0,
                                n_cols / 32,
                            );
                            let x1_q8_0 = std::slice::from_raw_parts(
                                x1_q8_0_ptr as *const quants::BlockQ8_0,
                                n_cols / 32,
                            );
                            for r in start_r..end_r {
                                let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                                let (v0, v1) =
                                    quants::vec_dot_q5_0_q8_0_2tokens_avx2(r_ptr, x0_q8_0, x1_q8_0);
                                out0[r] = v0;
                                out1[r] = v1;
                            }
                        } else {
                            let mut dequant_buf = vec![0.0f32; n_cols];
                            for r in start_r..end_r {
                                let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                                let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                                quants::dequantize_row_q5_0(row_slice, &mut dequant_buf);
                                out0[r] = quants::dot_f32(&dequant_buf, x0_f32);
                                out1[r] = quants::dot_f32(&dequant_buf, x1_f32);
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            let mut dequant_buf = vec![0.0f32; n_cols];
                            for r in start_r..end_r {
                                let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                                let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                                quants::dequantize_row_q5_0(row_slice, &mut dequant_buf);
                                out0[r] = quants::dot_f32(&dequant_buf, x0_f32);
                                out1[r] = quants::dot_f32(&dequant_buf, x1_f32);
                            }
                        }
                    }
                    8 => {
                        let mut dequant_buf = vec![0.0f32; n_cols];
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                            quants::dequantize_row_q8_0(row_slice, &mut dequant_buf);
                            out0[r] = quants::dot_f32(&dequant_buf, x0_f32);
                            out1[r] = quants::dot_f32(&dequant_buf, x1_f32);
                        }
                    }
                    2 => {
                        let mut dequant_buf = vec![0.0f32; n_cols];
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                            quants::dequantize_row_q4_0(row_slice, &mut dequant_buf);
                            out0[r] = quants::dot_f32(&dequant_buf, x0_f32);
                            out1[r] = quants::dot_f32(&dequant_buf, x1_f32);
                        }
                    }
                    20 => {
                        let mut dequant_buf = vec![0.0f32; n_cols];
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                            quants::dequantize_row_iq4_nl(row_slice, &mut dequant_buf);
                            out0[r] = quants::dot_f32(&dequant_buf, x0_f32);
                            out1[r] = quants::dot_f32(&dequant_buf, x1_f32);
                        }
                    }
                    _ => panic!("unhandled generic linear 2tokens dtype {dtype}"),
                }
            }
            GemvTask::GenericLinear3Tokens {
                out0_ptr,
                out1_ptr,
                out2_ptr,
                weight_ptr,
                x0_f32_ptr,
                x1_f32_ptr,
                x2_f32_ptr,
                x0_q8_k_ptr,
                x1_q8_k_ptr,
                x2_q8_k_ptr,
                x0_q8_0_ptr,
                x1_q8_0_ptr,
                x2_q8_0_ptr,
                n_rows,
                n_cols,
                dtype,
            } => {
                let chunk = (n_rows + num_workers - 1) / num_workers;
                let start_r = (worker_id * chunk).min(n_rows);
                let end_r = ((worker_id + 1) * chunk).min(n_rows);
                if start_r >= end_r {
                    return;
                }
                let (block_size, type_size) = match dtype {
                    0 => (1, 4),
                    2 => (32, 18),
                    6 => (32, 22),
                    8 => (32, 34),
                    12 => (256, 144),
                    13 => (256, 176),
                    14 => (256, 210),
                    18 => (256, 98),
                    20 => (32, 18),
                    21 => (256, 110),
                    22 => (256, 82),
                    other => panic!("unsupported dtype {other}"),
                };
                let row_bytes = (n_cols / block_size) * type_size;
                let x0_f32 = std::slice::from_raw_parts(x0_f32_ptr as *const f32, n_cols);
                let x1_f32 = std::slice::from_raw_parts(x1_f32_ptr as *const f32, n_cols);
                let x2_f32 = std::slice::from_raw_parts(x2_f32_ptr as *const f32, n_cols);
                let out0 = std::slice::from_raw_parts_mut(out0_ptr as *mut f32, n_rows);
                let out1 = std::slice::from_raw_parts_mut(out1_ptr as *mut f32, n_rows);
                let out2 = std::slice::from_raw_parts_mut(out2_ptr as *mut f32, n_rows);

                match dtype {
                    12 => {
                        if is_x86_feature_detected!("avx2")
                            && is_x86_feature_detected!("fma")
                            && is_x86_feature_detected!("f16c")
                        {
                            let ys0 = std::slice::from_raw_parts(
                                x0_q8_k_ptr as *const crate::quants::BlockQ8_K,
                                n_cols / 256,
                            );
                            let ys1 = std::slice::from_raw_parts(
                                x1_q8_k_ptr as *const crate::quants::BlockQ8_K,
                                n_cols / 256,
                            );
                            let ys2 = std::slice::from_raw_parts(
                                x2_q8_k_ptr as *const crate::quants::BlockQ8_K,
                                n_cols / 256,
                            );
                            for r in start_r..end_r {
                                let r_bytes = std::slice::from_raw_parts(
                                    (weight_ptr as *const u8).add(r * row_bytes),
                                    row_bytes,
                                );
                                let (v0, v1) = crate::quants::vec_dot_q4_k_q8_k_2tokens_avx2(
                                    r_bytes, ys0, ys1,
                                );
                                out0[r] = v0;
                                out1[r] = v1;
                                out2[r] = crate::quants::vec_dot_q4_k_q8_k_avx2(r_bytes, ys2);
                            }
                        } else {
                            use candle_core::quantized::k_quants::{BlockQ4K, BlockQ8K, GgmlType};
                            let ys0 = std::slice::from_raw_parts(
                                x0_q8_k_ptr as *const BlockQ8K,
                                n_cols / 256,
                            );
                            let ys1 = std::slice::from_raw_parts(
                                x1_q8_k_ptr as *const BlockQ8K,
                                n_cols / 256,
                            );
                            let ys2 = std::slice::from_raw_parts(
                                x2_q8_k_ptr as *const BlockQ8K,
                                n_cols / 256,
                            );
                            for r in start_r..end_r {
                                let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                                let xs = std::slice::from_raw_parts(
                                    r_ptr as *const BlockQ4K,
                                    n_cols / 256,
                                );
                                out0[r] = BlockQ4K::vec_dot(n_cols, xs, ys0).unwrap_or(0.0);
                                out1[r] = BlockQ4K::vec_dot(n_cols, xs, ys1).unwrap_or(0.0);
                                out2[r] = BlockQ4K::vec_dot(n_cols, xs, ys2).unwrap_or(0.0);
                            }
                        }
                    }
                    #[cfg(has_zig_kernels)]
                    13 if crate::zig_ffi::zig_simd_supported() => {
                        let nb = n_cols / 256;
                        let ys0 = x0_q8_k_ptr as *const crate::quants::BlockQ8_K;
                        let ys1 = x1_q8_k_ptr as *const crate::quants::BlockQ8_K;
                        let ys2 = x2_q8_k_ptr as *const crate::quants::BlockQ8_K;
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let (mut v0, mut v1) = (0.0f32, 0.0f32);
                            crate::zig_ffi::nio_zig_vec_dot_q5_k_q8_k_2tok(
                                r_ptr, ys0, ys1, nb, &mut v0, &mut v1,
                            );
                            out0[r] = v0;
                            out1[r] = v1;
                            out2[r] = crate::zig_ffi::nio_zig_vec_dot_q5_k_q8_k(r_ptr, ys2, nb);
                        }
                    }
                    13 => {
                        use candle_core::quantized::k_quants::{BlockQ5K, BlockQ8K, GgmlType};
                        let ys0 = std::slice::from_raw_parts(
                            x0_q8_k_ptr as *const BlockQ8K,
                            n_cols / 256,
                        );
                        let ys1 = std::slice::from_raw_parts(
                            x1_q8_k_ptr as *const BlockQ8K,
                            n_cols / 256,
                        );
                        let ys2 = std::slice::from_raw_parts(
                            x2_q8_k_ptr as *const BlockQ8K,
                            n_cols / 256,
                        );
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let xs =
                                std::slice::from_raw_parts(r_ptr as *const BlockQ5K, n_cols / 256);
                            out0[r] = BlockQ5K::vec_dot(n_cols, xs, ys0).unwrap_or(0.0);
                            out1[r] = BlockQ5K::vec_dot(n_cols, xs, ys1).unwrap_or(0.0);
                            out2[r] = BlockQ5K::vec_dot(n_cols, xs, ys2).unwrap_or(0.0);
                        }
                    }
                    14 => {
                        if is_x86_feature_detected!("avx2")
                            && is_x86_feature_detected!("fma")
                            && is_x86_feature_detected!("f16c")
                        {
                            let ys0 = std::slice::from_raw_parts(
                                x0_q8_k_ptr as *const crate::quants::BlockQ8_K,
                                n_cols / 256,
                            );
                            let ys1 = std::slice::from_raw_parts(
                                x1_q8_k_ptr as *const crate::quants::BlockQ8_K,
                                n_cols / 256,
                            );
                            let ys2 = std::slice::from_raw_parts(
                                x2_q8_k_ptr as *const crate::quants::BlockQ8_K,
                                n_cols / 256,
                            );
                            for r in start_r..end_r {
                                let r_bytes = std::slice::from_raw_parts(
                                    (weight_ptr as *const u8).add(r * row_bytes),
                                    row_bytes,
                                );
                                let (v0, v1) = crate::quants::vec_dot_q6_k_q8_k_2tokens_avx2(
                                    r_bytes, ys0, ys1,
                                );
                                out0[r] = v0;
                                out1[r] = v1;
                                out2[r] = crate::quants::vec_dot_q6_k_q8_k_avx2(r_bytes, ys2);
                            }
                        } else {
                            use candle_core::quantized::k_quants::{BlockQ6K, BlockQ8K, GgmlType};
                            let ys0 = std::slice::from_raw_parts(
                                x0_q8_k_ptr as *const BlockQ8K,
                                n_cols / 256,
                            );
                            let ys1 = std::slice::from_raw_parts(
                                x1_q8_k_ptr as *const BlockQ8K,
                                n_cols / 256,
                            );
                            let ys2 = std::slice::from_raw_parts(
                                x2_q8_k_ptr as *const BlockQ8K,
                                n_cols / 256,
                            );
                            for r in start_r..end_r {
                                let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                                let xs = std::slice::from_raw_parts(
                                    r_ptr as *const BlockQ6K,
                                    n_cols / 256,
                                );
                                out0[r] = BlockQ6K::vec_dot(n_cols, xs, ys0).unwrap_or(0.0);
                                out1[r] = BlockQ6K::vec_dot(n_cols, xs, ys1).unwrap_or(0.0);
                                out2[r] = BlockQ6K::vec_dot(n_cols, xs, ys2).unwrap_or(0.0);
                            }
                        }
                    }
                    21 => {
                        let mut dequant_buf = vec![0.0f32; n_cols];
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                            quants::dequantize_row_iq3_s(row_slice, &mut dequant_buf);
                            out0[r] = quants::dot_f32(&dequant_buf, x0_f32);
                            out1[r] = quants::dot_f32(&dequant_buf, x1_f32);
                            out2[r] = quants::dot_f32(&dequant_buf, x2_f32);
                        }
                    }
                    22 => {
                        let mut dequant_buf = vec![0.0f32; n_cols];
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                            quants::dequantize_row_iq2_s(row_slice, &mut dequant_buf);
                            out0[r] = quants::dot_f32(&dequant_buf, x0_f32);
                            out1[r] = quants::dot_f32(&dequant_buf, x1_f32);
                            out2[r] = quants::dot_f32(&dequant_buf, x2_f32);
                        }
                    }
                    18 => {
                        let nb = n_cols / 256;
                        let x0_q8_k = x0_q8_k_ptr as *const quants::BlockQ8_K;
                        let x1_q8_k = x1_q8_k_ptr as *const quants::BlockQ8_K;
                        let x2_q8_k = x2_q8_k_ptr as *const quants::BlockQ8_K;
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let (v0, v1, v2) = quants::vec_dot_iq3_xxs_q8_k_3tokens_avx2_ptr(
                                r_ptr, x0_q8_k, x1_q8_k, x2_q8_k, nb,
                            );
                            out0[r] = v0;
                            out1[r] = v1;
                            out2[r] = v2;
                        }
                    }
                    6 => {
                        #[cfg(target_arch = "x86_64")]
                        if x0_q8_0_ptr != 0 && x1_q8_0_ptr != 0 && x2_q8_0_ptr != 0 {
                            let x0_q8_0 = std::slice::from_raw_parts(
                                x0_q8_0_ptr as *const quants::BlockQ8_0,
                                n_cols / 32,
                            );
                            let x1_q8_0 = std::slice::from_raw_parts(
                                x1_q8_0_ptr as *const quants::BlockQ8_0,
                                n_cols / 32,
                            );
                            let x2_q8_0 = std::slice::from_raw_parts(
                                x2_q8_0_ptr as *const quants::BlockQ8_0,
                                n_cols / 32,
                            );
                            for r in start_r..end_r {
                                let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                                let (v0, v1, v2) = quants::vec_dot_q5_0_q8_0_3tokens_avx2(
                                    r_ptr, x0_q8_0, x1_q8_0, x2_q8_0,
                                );
                                out0[r] = v0;
                                out1[r] = v1;
                                out2[r] = v2;
                            }
                        } else {
                            let mut dequant_buf = vec![0.0f32; n_cols];
                            for r in start_r..end_r {
                                let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                                let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                                quants::dequantize_row_q5_0(row_slice, &mut dequant_buf);
                                out0[r] = quants::dot_f32(&dequant_buf, x0_f32);
                                out1[r] = quants::dot_f32(&dequant_buf, x1_f32);
                                out2[r] = quants::dot_f32(&dequant_buf, x2_f32);
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            let mut dequant_buf = vec![0.0f32; n_cols];
                            for r in start_r..end_r {
                                let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                                let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                                quants::dequantize_row_q5_0(row_slice, &mut dequant_buf);
                                out0[r] = quants::dot_f32(&dequant_buf, x0_f32);
                                out1[r] = quants::dot_f32(&dequant_buf, x1_f32);
                                out2[r] = quants::dot_f32(&dequant_buf, x2_f32);
                            }
                        }
                    }
                    8 => {
                        let mut dequant_buf = vec![0.0f32; n_cols];
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                            quants::dequantize_row_q8_0(row_slice, &mut dequant_buf);
                            out0[r] = quants::dot_f32(&dequant_buf, x0_f32);
                            out1[r] = quants::dot_f32(&dequant_buf, x1_f32);
                            out2[r] = quants::dot_f32(&dequant_buf, x2_f32);
                        }
                    }
                    2 => {
                        let mut dequant_buf = vec![0.0f32; n_cols];
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                            quants::dequantize_row_q4_0(row_slice, &mut dequant_buf);
                            out0[r] = quants::dot_f32(&dequant_buf, x0_f32);
                            out1[r] = quants::dot_f32(&dequant_buf, x1_f32);
                            out2[r] = quants::dot_f32(&dequant_buf, x2_f32);
                        }
                    }
                    20 => {
                        let mut dequant_buf = vec![0.0f32; n_cols];
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let row_slice = std::slice::from_raw_parts(r_ptr, row_bytes);
                            quants::dequantize_row_iq4_nl(row_slice, &mut dequant_buf);
                            out0[r] = quants::dot_f32(&dequant_buf, x0_f32);
                            out1[r] = quants::dot_f32(&dequant_buf, x1_f32);
                            out2[r] = quants::dot_f32(&dequant_buf, x2_f32);
                        }
                    }
                    _ => panic!("unhandled generic linear 3tokens dtype {dtype}"),
                }
            }
            GemvTask::GenericLinearBatch {
                out_ptrs_ptr,
                weight_ptr,
                x_f32_ptrs_ptr,
                x_q8_k_ptrs_ptr,
                x_q8_0_ptrs_ptr: _,
                batch_len,
                n_rows,
                n_cols,
                dtype,
            } => {
                let chunk = (n_rows + num_workers - 1) / num_workers;
                let start_r = (worker_id * chunk).min(n_rows);
                let end_r = ((worker_id + 1) * chunk).min(n_rows);
                if start_r >= end_r || batch_len == 0 {
                    return;
                }
                let (block_size, type_size) = match dtype {
                    0 => (1, 4),
                    2 => (32, 18),
                    6 => (32, 22),
                    8 => (32, 34),
                    12 => (256, 144),
                    13 => (256, 176),
                    14 => (256, 210),
                    20 => (32, 18),
                    21 => (256, 110),
                    22 => (256, 82),
                    other => panic!("unsupported batch dtype {other}"),
                };
                let row_bytes = (n_cols / block_size) * type_size;
                let out_ptrs = std::slice::from_raw_parts(out_ptrs_ptr as *const usize, batch_len);
                let x_f32_ptrs =
                    std::slice::from_raw_parts(x_f32_ptrs_ptr as *const usize, batch_len);
                let x_q8_k_ptrs =
                    std::slice::from_raw_parts(x_q8_k_ptrs_ptr as *const usize, batch_len);
                let has_avx2 = is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("fma")
                    && is_x86_feature_detected!("f16c");

                match dtype {
                    #[cfg(all(has_zig_kernels, not(target_arch = "x86_64")))]
                    12 if crate::zig_ffi::zig_simd_supported() => {
                        let nb = n_cols / 256;
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let mut t = 0;
                            while t + 3 < batch_len {
                                let mut out4 = [0.0f32; 4];
                                crate::zig_ffi::nio_zig_vec_dot_q4_k_q8_k_4tok(
                                    r_ptr,
                                    x_q8_k_ptrs[t] as *const crate::quants::BlockQ8_K,
                                    x_q8_k_ptrs[t + 1] as *const crate::quants::BlockQ8_K,
                                    x_q8_k_ptrs[t + 2] as *const crate::quants::BlockQ8_K,
                                    x_q8_k_ptrs[t + 3] as *const crate::quants::BlockQ8_K,
                                    nb,
                                    out4.as_mut_ptr(),
                                );
                                *(out_ptrs[t] as *mut f32).add(r) = out4[0];
                                *(out_ptrs[t + 1] as *mut f32).add(r) = out4[1];
                                *(out_ptrs[t + 2] as *mut f32).add(r) = out4[2];
                                *(out_ptrs[t + 3] as *mut f32).add(r) = out4[3];
                                t += 4;
                            }
                            while t + 1 < batch_len {
                                let (mut v0, mut v1) = (0.0f32, 0.0f32);
                                crate::zig_ffi::nio_zig_vec_dot_q4_k_q8_k_2tok(
                                    r_ptr,
                                    x_q8_k_ptrs[t] as *const crate::quants::BlockQ8_K,
                                    x_q8_k_ptrs[t + 1] as *const crate::quants::BlockQ8_K,
                                    nb,
                                    &mut v0,
                                    &mut v1,
                                );
                                *(out_ptrs[t] as *mut f32).add(r) = v0;
                                *(out_ptrs[t + 1] as *mut f32).add(r) = v1;
                                t += 2;
                            }
                            if t < batch_len {
                                *(out_ptrs[t] as *mut f32).add(r) =
                                    crate::zig_ffi::nio_zig_vec_dot_q4_k_q8_k(
                                        r_ptr,
                                        x_q8_k_ptrs[t] as *const crate::quants::BlockQ8_K,
                                        nb,
                                    );
                            }
                        }
                    }
                    #[cfg(all(has_zig_kernels, not(target_arch = "x86_64")))]
                    14 if crate::zig_ffi::zig_simd_supported() => {
                        let nb = n_cols / 256;
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let mut t = 0;
                            while t + 3 < batch_len {
                                let mut out4 = [0.0f32; 4];
                                crate::zig_ffi::nio_zig_vec_dot_q6_k_q8_k_4tok(
                                    r_ptr,
                                    x_q8_k_ptrs[t] as *const crate::quants::BlockQ8_K,
                                    x_q8_k_ptrs[t + 1] as *const crate::quants::BlockQ8_K,
                                    x_q8_k_ptrs[t + 2] as *const crate::quants::BlockQ8_K,
                                    x_q8_k_ptrs[t + 3] as *const crate::quants::BlockQ8_K,
                                    nb,
                                    out4.as_mut_ptr(),
                                );
                                *(out_ptrs[t] as *mut f32).add(r) = out4[0];
                                *(out_ptrs[t + 1] as *mut f32).add(r) = out4[1];
                                *(out_ptrs[t + 2] as *mut f32).add(r) = out4[2];
                                *(out_ptrs[t + 3] as *mut f32).add(r) = out4[3];
                                t += 4;
                            }
                            while t + 1 < batch_len {
                                let (mut v0, mut v1) = (0.0f32, 0.0f32);
                                crate::zig_ffi::nio_zig_vec_dot_q6_k_q8_k_2tok(
                                    r_ptr,
                                    x_q8_k_ptrs[t] as *const crate::quants::BlockQ8_K,
                                    x_q8_k_ptrs[t + 1] as *const crate::quants::BlockQ8_K,
                                    nb,
                                    &mut v0,
                                    &mut v1,
                                );
                                *(out_ptrs[t] as *mut f32).add(r) = v0;
                                *(out_ptrs[t + 1] as *mut f32).add(r) = v1;
                                t += 2;
                            }
                            if t < batch_len {
                                *(out_ptrs[t] as *mut f32).add(r) =
                                    crate::zig_ffi::nio_zig_vec_dot_q6_k_q8_k(
                                        r_ptr,
                                        x_q8_k_ptrs[t] as *const crate::quants::BlockQ8_K,
                                        nb,
                                    );
                            }
                        }
                    }
                    #[cfg(has_zig_kernels)]
                    13 if crate::zig_ffi::zig_simd_supported() => {
                        let nb = n_cols / 256;
                        for r in start_r..end_r {
                            let r_ptr = (weight_ptr as *const u8).add(r * row_bytes);
                            let mut t = 0;
                            while t + 1 < batch_len {
                                let (mut v0, mut v1) = (0.0f32, 0.0f32);
                                crate::zig_ffi::nio_zig_vec_dot_q5_k_q8_k_2tok(
                                    r_ptr,
                                    x_q8_k_ptrs[t] as *const crate::quants::BlockQ8_K,
                                    x_q8_k_ptrs[t + 1] as *const crate::quants::BlockQ8_K,
                                    nb,
                                    &mut v0,
                                    &mut v1,
                                );
                                *(out_ptrs[t] as *mut f32).add(r) = v0;
                                *(out_ptrs[t + 1] as *mut f32).add(r) = v1;
                                t += 2;
                            }
                            if t < batch_len {
                                *(out_ptrs[t] as *mut f32).add(r) =
                                    crate::zig_ffi::nio_zig_vec_dot_q5_k_q8_k(
                                        r_ptr,
                                        x_q8_k_ptrs[t] as *const crate::quants::BlockQ8_K,
                                        nb,
                                    );
                            }
                        }
                    }
                    12 if has_avx2 => {
                        let nb = n_cols / 256;
                        for r in start_r..end_r {
                            let r_bytes = std::slice::from_raw_parts(
                                (weight_ptr as *const u8).add(r * row_bytes),
                                row_bytes,
                            );
                            let mut t = 0;
                            while t + 1 < batch_len {
                                let ys0 = std::slice::from_raw_parts(
                                    x_q8_k_ptrs[t] as *const crate::quants::BlockQ8_K,
                                    nb,
                                );
                                let ys1 = std::slice::from_raw_parts(
                                    x_q8_k_ptrs[t + 1] as *const crate::quants::BlockQ8_K,
                                    nb,
                                );
                                let (v0, v1) = crate::quants::vec_dot_q4_k_q8_k_2tokens_avx2(
                                    r_bytes, ys0, ys1,
                                );
                                *(out_ptrs[t] as *mut f32).add(r) = v0;
                                *(out_ptrs[t + 1] as *mut f32).add(r) = v1;
                                t += 2;
                            }
                            if t < batch_len {
                                let ys = std::slice::from_raw_parts(
                                    x_q8_k_ptrs[t] as *const crate::quants::BlockQ8_K,
                                    nb,
                                );
                                *(out_ptrs[t] as *mut f32).add(r) =
                                    crate::quants::vec_dot_q4_k_q8_k_avx2(r_bytes, ys);
                            }
                        }
                    }
                    14 if has_avx2 => {
                        let nb = n_cols / 256;
                        for r in start_r..end_r {
                            let r_bytes = std::slice::from_raw_parts(
                                (weight_ptr as *const u8).add(r * row_bytes),
                                row_bytes,
                            );
                            let mut t = 0;
                            while t + 1 < batch_len {
                                let ys0 = std::slice::from_raw_parts(
                                    x_q8_k_ptrs[t] as *const crate::quants::BlockQ8_K,
                                    nb,
                                );
                                let ys1 = std::slice::from_raw_parts(
                                    x_q8_k_ptrs[t + 1] as *const crate::quants::BlockQ8_K,
                                    nb,
                                );
                                let (v0, v1) = crate::quants::vec_dot_q6_k_q8_k_2tokens_avx2(
                                    r_bytes, ys0, ys1,
                                );
                                *(out_ptrs[t] as *mut f32).add(r) = v0;
                                *(out_ptrs[t + 1] as *mut f32).add(r) = v1;
                                t += 2;
                            }
                            if t < batch_len {
                                let ys = std::slice::from_raw_parts(
                                    x_q8_k_ptrs[t] as *const crate::quants::BlockQ8_K,
                                    nb,
                                );
                                *(out_ptrs[t] as *mut f32).add(r) =
                                    crate::quants::vec_dot_q6_k_q8_k_avx2(r_bytes, ys);
                            }
                        }
                    }
                    12 => {
                        use candle_core::quantized::k_quants::{BlockQ4K, BlockQ8K, GgmlType};
                        let nb = n_cols / 256;
                        for r in start_r..end_r {
                            let xs = std::slice::from_raw_parts(
                                (weight_ptr as *const u8).add(r * row_bytes) as *const BlockQ4K,
                                nb,
                            );
                            for t in 0..batch_len {
                                let ys = std::slice::from_raw_parts(
                                    x_q8_k_ptrs[t] as *const BlockQ8K,
                                    nb,
                                );
                                *(out_ptrs[t] as *mut f32).add(r) =
                                    BlockQ4K::vec_dot(n_cols, xs, ys).unwrap_or(0.0);
                            }
                        }
                    }
                    13 => {
                        use candle_core::quantized::k_quants::{BlockQ5K, BlockQ8K, GgmlType};
                        let nb = n_cols / 256;
                        for r in start_r..end_r {
                            let xs = std::slice::from_raw_parts(
                                (weight_ptr as *const u8).add(r * row_bytes) as *const BlockQ5K,
                                nb,
                            );
                            for t in 0..batch_len {
                                let ys = std::slice::from_raw_parts(
                                    x_q8_k_ptrs[t] as *const BlockQ8K,
                                    nb,
                                );
                                *(out_ptrs[t] as *mut f32).add(r) =
                                    BlockQ5K::vec_dot(n_cols, xs, ys).unwrap_or(0.0);
                            }
                        }
                    }
                    14 => {
                        use candle_core::quantized::k_quants::{BlockQ6K, BlockQ8K, GgmlType};
                        let nb = n_cols / 256;
                        for r in start_r..end_r {
                            let xs = std::slice::from_raw_parts(
                                (weight_ptr as *const u8).add(r * row_bytes) as *const BlockQ6K,
                                nb,
                            );
                            for t in 0..batch_len {
                                let ys = std::slice::from_raw_parts(
                                    x_q8_k_ptrs[t] as *const BlockQ8K,
                                    nb,
                                );
                                *(out_ptrs[t] as *mut f32).add(r) =
                                    BlockQ6K::vec_dot(n_cols, xs, ys).unwrap_or(0.0);
                            }
                        }
                    }
                    0 | 2 | 6 | 8 | 20 | 21 | 22 => {
                        let mut dequant_buf = vec![0.0f32; n_cols];
                        for r in start_r..end_r {
                            let row_slice = std::slice::from_raw_parts(
                                (weight_ptr as *const u8).add(r * row_bytes),
                                row_bytes,
                            );
                            match dtype {
                                0 => {
                                    let f32_slice = std::slice::from_raw_parts(
                                        row_slice.as_ptr() as *const f32,
                                        n_cols,
                                    );
                                    dequant_buf.copy_from_slice(f32_slice);
                                }
                                2 => quants::dequantize_row_q4_0(row_slice, &mut dequant_buf),
                                6 => quants::dequantize_row_q5_0(row_slice, &mut dequant_buf),
                                8 => quants::dequantize_row_q8_0(row_slice, &mut dequant_buf),
                                20 => quants::dequantize_row_iq4_nl(row_slice, &mut dequant_buf),
                                21 => quants::dequantize_row_iq3_s(row_slice, &mut dequant_buf),
                                22 => quants::dequantize_row_iq2_s(row_slice, &mut dequant_buf),
                                _ => unreachable!(),
                            }
                            for t in 0..batch_len {
                                let xf =
                                    std::slice::from_raw_parts(x_f32_ptrs[t] as *const f32, n_cols);
                                *(out_ptrs[t] as *mut f32).add(r) =
                                    quants::dot_f32(&dequant_buf, xf);
                            }
                        }
                    }
                    _ => panic!("unhandled generic linear batch dtype {dtype}"),
                }
            }
            GemvTask::VocabQ5K {
                weight_ptr,
                x_q8_k_ptr,
                n_cols,
                start_tok,
                vocab_count,
                bytes_per_token,
                suppress_eos,
                history_ptr,
                history_len,
                suppressed_ptr,
                suppressed_len,
                repeat_penalty,
                top_tok_ptr,
                top_score_ptr,
            } => {
                let chunk = (vocab_count + num_workers - 1) / num_workers;
                let worker_start = (start_tok + worker_id * chunk).min(start_tok + vocab_count);
                let worker_end = (start_tok + (worker_id + 1) * chunk).min(start_tok + vocab_count);
                if worker_start >= worker_end {
                    return;
                }
                use candle_core::quantized::k_quants::{
                    BlockQ4K, BlockQ5K, BlockQ6K, BlockQ8K, GgmlType,
                };
                let nb = n_cols / 256;
                let ys = std::slice::from_raw_parts(x_q8_k_ptr as *const BlockQ8K, nb);
                let recent_slice =
                    std::slice::from_raw_parts(history_ptr as *const u32, history_len);
                let suppressed =
                    std::slice::from_raw_parts(suppressed_ptr as *const u32, suppressed_len);
                let pen = repeat_penalty;
                let has_avx2 = is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("fma")
                    && is_x86_feature_detected!("f16c");
                let ys_q8k =
                    std::slice::from_raw_parts(x_q8_k_ptr as *const crate::quants::BlockQ8_K, nb);
                let block_type_bytes = bytes_per_token / nb;

                let mut best_score = f32::NEG_INFINITY;
                let mut best_tok = worker_start as u32;

                let is_blocked = |tok_id: u32| -> bool {
                    (suppress_eos
                        && (tok_id == 0
                            || tok_id == 1
                            || tok_id == 2
                            || tok_id == 151645
                            || tok_id == 151643))
                        || (!suppressed.is_empty() && suppressed.contains(&tok_id))
                };

                let mut tok_id = worker_start as u32;
                if has_avx2 && (block_type_bytes == 144 || block_type_bytes == 210) {
                    while (tok_id as usize) + 1 < worker_end {
                        let t0 = tok_id;
                        let t1 = tok_id + 1;
                        let r0_ptr = (weight_ptr as *const u8).add((t0 as usize) * bytes_per_token);
                        let r1_ptr = r0_ptr.add(bytes_per_token);
                        let r0 = std::slice::from_raw_parts(r0_ptr, bytes_per_token);
                        let r1 = std::slice::from_raw_parts(r1_ptr, bytes_per_token);
                        let (v0, v1) = if block_type_bytes == 144 {
                            crate::quants::vec_dot_q4_k_q8_k_2rows_avx2(r0, r1, ys_q8k)
                        } else {
                            crate::quants::vec_dot_q6_k_q8_k_2rows_avx2(r0, r1, ys_q8k)
                        };
                        if !is_blocked(t0) && v0 > best_score {
                            let s0 = crate::decoding::repetition_score(v0, t0, recent_slice, pen);
                            if s0 > best_score {
                                best_score = s0;
                                best_tok = t0;
                            }
                        }
                        if !is_blocked(t1) && v1 > best_score {
                            let s1 = crate::decoding::repetition_score(v1, t1, recent_slice, pen);
                            if s1 > best_score {
                                best_score = s1;
                                best_tok = t1;
                            }
                        }
                        tok_id += 2;
                    }
                }

                while (tok_id as usize) < worker_end {
                    if is_blocked(tok_id) {
                        tok_id += 1;
                        continue;
                    }
                    let row_offset = (tok_id as usize) * bytes_per_token;
                    let row_ptr = (weight_ptr as *const u8).add(row_offset);
                    let val = match block_type_bytes {
                        144 => {
                            if has_avx2 {
                                let r_bytes = std::slice::from_raw_parts(row_ptr, bytes_per_token);
                                crate::quants::vec_dot_q4_k_q8_k_avx2(r_bytes, ys_q8k)
                            } else {
                                let xs = std::slice::from_raw_parts(row_ptr as *const BlockQ4K, nb);
                                BlockQ4K::vec_dot(n_cols, xs, ys).unwrap_or(f32::NEG_INFINITY)
                            }
                        }
                        210 => {
                            if has_avx2 {
                                let r_bytes = std::slice::from_raw_parts(row_ptr, bytes_per_token);
                                crate::quants::vec_dot_q6_k_q8_k_avx2(r_bytes, ys_q8k)
                            } else {
                                let xs = std::slice::from_raw_parts(row_ptr as *const BlockQ6K, nb);
                                BlockQ6K::vec_dot(n_cols, xs, ys).unwrap_or(f32::NEG_INFINITY)
                            }
                        }
                        _ => {
                            let xs = std::slice::from_raw_parts(row_ptr as *const BlockQ5K, nb);
                            BlockQ5K::vec_dot(n_cols, xs, ys).unwrap_or(f32::NEG_INFINITY)
                        }
                    };
                    if val > best_score {
                        let score =
                            crate::decoding::repetition_score(val, tok_id, recent_slice, pen);
                        if score > best_score {
                            best_score = score;
                            best_tok = tok_id;
                        }
                    }
                    tok_id += 1;
                }
                let top_toks = std::slice::from_raw_parts_mut(top_tok_ptr as *mut u32, num_workers);
                let top_scores =
                    std::slice::from_raw_parts_mut(top_score_ptr as *mut f32, num_workers);
                top_toks[worker_id] = best_tok;
                top_scores[worker_id] = best_score;
            }
        }
    }
}

#[allow(dead_code)]
struct SharedState {
    task: std::cell::UnsafeCell<Option<GemvTask>>,
    generation: AtomicU32,
    done_count: AtomicU32,
    running: AtomicBool,
    spinning: AtomicBool,
    mutex: Mutex<()>,
    condvar: Condvar,
}

unsafe impl Sync for SharedState {}

#[cfg(target_os = "linux")]
#[allow(dead_code)]
unsafe fn pin_thread_to_cpu(cpu_id: usize) {
    let mut set: libc::cpu_set_t = std::mem::zeroed();
    libc::CPU_SET(cpu_id, &mut set);
    libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
}

#[cfg(not(target_os = "linux"))]
#[allow(dead_code)]
unsafe fn pin_thread_to_cpu(_cpu_id: usize) {}

#[cfg(any(test, not(target_arch = "x86_64")))]
#[path = "pool_scalar.rs"]
mod scalar;

pub struct SpinThreadPool {
    shared: Arc<SharedState>,
    _threads: Vec<JoinHandle<()>>,
    workers: usize,
}

impl SpinThreadPool {
    pub fn new() -> Self {
        Self::new_single_threaded()
    }

    pub fn new_single_threaded() -> Self {
        let workers = std::env::var("NIOXS_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get().min(4))
                    .unwrap_or(4)
            });
        let shared = Arc::new(SharedState {
            task: std::cell::UnsafeCell::new(None),
            generation: AtomicU32::new(0),
            done_count: AtomicU32::new(0),
            running: AtomicBool::new(false),
            spinning: AtomicBool::new(false),
            mutex: Mutex::new(()),
            condvar: Condvar::new(),
        });
        Self {
            shared,
            _threads: Vec::new(),
            workers,
        }
    }

    #[inline(always)]
    pub fn num_workers(&self) -> usize {
        self.workers
    }

    #[inline(always)]
    pub fn run_task(&self, task: GemvTask) {
        let num_workers = self.num_workers();
        if num_workers <= 1 || !task.is_heavy() {
            unsafe {
                task.execute(0, 1);
            }
            return;
        }

        rayon::scope(|s| {
            for worker_id in 1..num_workers {
                s.spawn(move |_| unsafe {
                    task.execute(worker_id, num_workers);
                });
            }
            unsafe {
                task.execute(0, num_workers);
            }
        });
    }

    pub fn park(&self) {}

    pub fn unpark(&self) {}
}

impl Drop for SpinThreadPool {
    fn drop(&mut self) {
        self.shared.running.store(false, Ordering::Release);
        self.shared.spinning.store(false, Ordering::Release);
        let _guard = self.shared.mutex.lock().unwrap();
        self.shared.condvar.notify_all();
    }
}
