// Nio WebGPU SwiGLU Compute Shader
// Computes out[i] = silu(gate[i]) * up[i]

struct SwigluParams {
    dim: u32,
}

@group(0) @binding(0) var<uniform> params: SwigluParams;
@group(0) @binding(1) var<storage, read> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.dim) {
        return;
    }
    let g = gate[i];
    let silu_g = g / (1.0 + exp(-g));
    out[i] = silu_g * up[i];
}
