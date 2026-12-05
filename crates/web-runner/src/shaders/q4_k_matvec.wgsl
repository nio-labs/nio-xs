// Nio WebGPU Q4_K Matrix-Vector Multiply Compute Shader
// Each workgroup (64 threads) computes one output element y[row] = dot(W_q4k[row, :], x[:]).
// Q4_K super-block = 256 weights = 144 bytes = 36 u32 words:
//   word 0: (d: f16, dmin: f16)
//   words 1..3 (12 bytes): 6-bit packed scales & mins
//   words 4..35 (128 bytes): 256 4-bit quantized weights

struct Params {
    rows: u32,
    blocks_per_row: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> weights: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

var<workgroup> shared_sum: array<f32, 64>;

fn f16_to_f32(bits: u32) -> f32 {
    let v = unpack2x16float(bits & 0xFFFFu);
    return v.x;
}

fn read_byte(base_word: u32, byte_idx: u32) -> u32 {
    let w = weights[base_word + (byte_idx >> 2u)];
    return (w >> ((byte_idx & 3u) * 8u)) & 0xFFu;
}

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg_id.x;
    if (row >= params.rows) {
        return;
    }

    let tid = lid.x;
    let row_word_base = row * params.blocks_per_row * 36u;
    var acc: f32 = 0.0;

    var blk: u32 = tid;
    loop {
        if (blk >= params.blocks_per_row) {
            break;
        }
        let bw = row_word_base + blk * 36u;
        let header = weights[bw];
        let d_pair = unpack2x16float(header);
        let d = d_pair.x;
        let dmin = d_pair.y;

        let x_base = blk * 256u;

        // 8 sub-blocks of 32 weights each (4 pairs of 64 weights)
        for (var j: u32 = 0u; j < 4u; j = j + 1u) {
            let is0 = j * 2u;
            let is1 = is0 + 1u;

            // Unpack 6-bit scale & min for sub-block is0 and is1 from scales[0..12] (at byte offset 4)
            var sc0: u32 = 0u;
            var mn0: u32 = 0u;
            var sc1: u32 = 0u;
            var mn1: u32 = 0u;

            if (is0 < 4u) {
                sc0 = read_byte(bw, 4u + is0) & 63u;
                mn0 = read_byte(bw, 4u + is0 + 4u) & 63u;
                sc1 = read_byte(bw, 4u + is1) & 63u;
                mn1 = read_byte(bw, 4u + is1 + 4u) & 63u;
            } else {
                let b_is0 = read_byte(bw, 4u + is0 + 4u);
                let b_sc0 = read_byte(bw, 4u + is0 - 4u);
                let b_mn0 = read_byte(bw, 4u + is0);
                sc0 = (b_is0 & 0x0Fu) | ((b_sc0 >> 6u) << 4u);
                mn0 = (b_is0 >> 4u) | ((b_mn0 >> 6u) << 4u);

                let b_is1 = read_byte(bw, 4u + is1 + 4u);
                let b_sc1 = read_byte(bw, 4u + is1 - 4u);
                let b_mn1 = read_byte(bw, 4u + is1);
                sc1 = (b_is1 & 0x0Fu) | ((b_sc1 >> 6u) << 4u);
                mn1 = (b_is1 >> 4u) | ((b_mn1 >> 6u) << 4u);
            }

            let d0 = d * f32(sc0);
            let m0 = dmin * f32(mn0);
            let d1 = d * f32(sc1);
            let m1 = dmin * f32(mn1);

            // 32 bytes of qs per 64 weights (low nibbles = first 32, high nibbles = next 32)
            let q_byte_base = 16u + j * 32u;
            let x_sub = x_base + j * 64u;
            for (var l: u32 = 0u; l < 32u; l = l + 1u) {
                let qb = read_byte(bw, q_byte_base + l);
                let w0 = d0 * f32(qb & 0x0Fu) - m0;
                let w1 = d1 * f32(qb >> 4u) - m1;
                acc += w0 * x[x_sub + l] + w1 * x[x_sub + 32u + l];
            }
        }

        blk += 64u;
    }

    shared_sum[tid] = acc;
    workgroupBarrier();

    var stride: u32 = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u) {
        y[row] = shared_sum[0];
    }
}
