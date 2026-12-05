// Nio WebGPU RMSNorm Compute Shader
// Computes out[i] = x[i] * rsqrt(mean(x^2) + eps) * weight[i]

struct RmsParams {
    dim: u32,
    eps: f32,
}

@group(0) @binding(0) var<uniform> params: RmsParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> partial_sq: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var sq_sum: f32 = 0.0;

    var i: u32 = tid;
    loop {
        if (i >= params.dim) {
            break;
        }
        let v = x[i];
        sq_sum += v * v;
        i += 64u;
    }

    partial_sq[tid] = sq_sum;
    workgroupBarrier();

    var stride: u32 = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            partial_sq[tid] += partial_sq[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    let rms_inv = inverseSqrt(partial_sq[0] / f32(params.dim) + params.eps);

    i = tid;
    loop {
        if (i >= params.dim) {
            break;
        }
        out[i] = x[i] * rms_inv * weight[i];
        i += 64u;
    }
}
