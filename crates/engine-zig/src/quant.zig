const std = @import("std");
const math = std.math;

pub const QK_K = 256;
pub const K_SCALE_SIZE = 12;

/// Standard GGML block_q4_K (256 values in 144 bytes)
pub const BlockQ4_K = extern struct {
    d: f16, // delta
    dmin: f16, // min delta
    scales: [K_SCALE_SIZE]u8, // 12 bytes of 6-bit scales
    qs: [QK_K / 2]u8, // 128 bytes of nibbles
};

/// Standard GGML block_q8_0 (32 values in 34 bytes)
pub const BlockQ8_0 = extern struct {
    d: f16,
    qs: [32]i8,
};

/// Fast dequantization of a single Q4_K block (256 elements) into an f32 buffer
pub fn dequantizeQ4_K(block: *const BlockQ4_K, out: *[QK_K]f32) void {
    const d: f32 = @floatCast(block.d);
    const min: f32 = @floatCast(block.dmin);

    // Unpack scales
    var sc: [8]u8 = undefined;
    var msc: [8]u8 = undefined;

    const s = &block.scales;
    sc[0] = s[0] & 63;
    sc[1] = s[1] & 63;
    sc[2] = s[2] & 63;
    sc[3] = s[3] & 63;
    sc[4] = s[4] & 63;
    sc[5] = s[5] & 63;
    sc[6] = s[6] & 63;
    sc[7] = s[7] & 63;

    msc[0] = (s[0] >> 6) | ((s[8] & 0x03) << 2);
    msc[1] = (s[1] >> 6) | ((s[8] & 0x0c) >> 0);
    msc[2] = (s[2] >> 6) | ((s[8] & 0x30) >> 2);
    msc[3] = (s[3] >> 6) | ((s[8] & 0xc0) >> 4);
    msc[4] = (s[4] >> 6) | ((s[9] & 0x03) << 2);
    msc[5] = (s[5] >> 6) | ((s[9] & 0x0c) >> 0);
    msc[6] = (s[6] >> 6) | ((s[9] & 0x30) >> 2);
    msc[7] = (s[7] >> 6) | ((s[9] & 0xc0) >> 4);

    var idx: usize = 0;
    var q_idx: usize = 0;

    // 8 sub-blocks of 32 elements each
    inline for (0..8) |sb| {
        const d_sub = d * @as(f32, @floatFromInt(sc[sb]));
        const m_sub = min * @as(f32, @floatFromInt(msc[sb]));

        inline for (0..16) |_| {
            const byte = block.qs[q_idx];
            q_idx += 1;
            const q0: f32 = @floatFromInt(byte & 0x0F);
            const q1: f32 = @floatFromInt(byte >> 4);

            out[idx] = q0 * d_sub - m_sub;
            out[idx + 1] = q1 * d_sub - m_sub;
            idx += 2;
        }
    }
}

/// SIMD Vectorized dot-product of dequantized block against an f32 activation vector
pub fn vecDotF32(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    const Vec8 = @Vector(8, f32);
    var sum_vec: Vec8 = @splat(0.0);

    const n = a.len;
    const n_vec = n - (n % 8);
    var i: usize = 0;

    while (i < n_vec) : (i += 8) {
        const va: Vec8 = a[i..][0..8].*;
        const vb: Vec8 = b[i..][0..8].*;
        sum_vec += va * vb;
    }

    var sum: f32 = @reduce(.Add, sum_vec);
    while (i < n) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}

/// Matching Rust `#[repr(C)] BlockQ8_K` (292 bytes)
pub const BlockQ8_K = extern struct {
    d: f32,
    qs: [QK_K]i8,
    bsums: [QK_K / 16]i16,
};

/// Standard GGML block_q6_K (256 values in 210 bytes)
pub const BlockQ6_K = extern struct {
    ql: [QK_K / 2]u8,
    qh: [QK_K / 4]u8,
    scales: [QK_K / 16]i8,
    d: f16,
};

/// Standard GGML block_q5_K (256 values in 176 bytes)
pub const BlockQ5_K = extern struct {
    d: f16,
    dmin: f16,
    scales: [K_SCALE_SIZE]u8,
    qh: [QK_K / 8]u8,
    qs: [QK_K / 2]u8,
};

inline fn getScaleMinK4(j: usize, q: *const [K_SCALE_SIZE]u8) struct { sc: i32, m: i32 } {
    if (j < 4) {
        return .{
            .sc = @as(i32, q[j] & 63),
            .m = @as(i32, q[j + 4] & 63),
        };
    } else {
        return .{
            .sc = @as(i32, (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4)),
            .m = @as(i32, (q[j + 4] >> 4) | ((q[j] >> 6) << 4)),
        };
    }
}

/// Parameterized N-token SIMD Q4_K x Q8_K dot product (N = 1, 2, 4)
pub fn vecDotQ4_K_Q8_K_N(
    comptime N: usize,
    w_ptr: [*]const u8,
    x_ptrs: [N][*]const BlockQ8_K,
    nb: usize,
    out: *[N]f32,
) void {
    const V32u8 = @Vector(32, u8);
    const V32i8 = @Vector(32, i8);
    const V32i16 = @Vector(32, i16);
    const mask0f: V32u8 = @splat(0x0F);

    var acc = [_]f32{0.0} ** N;
    const blocks: [*]const BlockQ4_K = @ptrCast(@alignCast(w_ptr));

    for (0..nb) |b| {
        const blk = &blocks[b];
        const d: f32 = @floatCast(blk.d);
        const dmin: f32 = @floatCast(blk.dmin);

        var sum_d = [_]i32{0} ** N;
        var sum_m = [_]i32{0} ** N;

        inline for (0..4) |it| {
            const sm0 = getScaleMinK4(it * 2, &blk.scales);
            const sm1 = getScaleMinK4(it * 2 + 1, &blk.scales);

            const q_bytes: V32u8 = blk.qs[it * 32 ..][0..32].*;
            const w0: V32i16 = @intCast(q_bytes & mask0f);
            const w1: V32i16 = @intCast(q_bytes >> @as(V32u8, @splat(4)));

            inline for (0..N) |t| {
                const xb = &x_ptrs[t][b];
                const q8_0_i8: V32i8 = xb.qs[it * 64 ..][0..32].*;
                const q8_1_i8: V32i8 = xb.qs[it * 64 + 32 ..][0..32].*;
                const q8_0: V32i16 = @intCast(q8_0_i8);
                const q8_1: V32i16 = @intCast(q8_1_i8);

                const p0: @Vector(32, i32) = @as(@Vector(32, i32), w0) * @as(@Vector(32, i32), q8_0);
                const p1: @Vector(32, i32) = @as(@Vector(32, i32), w1) * @as(@Vector(32, i32), q8_1);
                sum_d[t] += sm0.sc * @reduce(.Add, p0) + sm1.sc * @reduce(.Add, p1);

                const bsum0 = @as(i32, xb.bsums[it * 4 + 0]) + @as(i32, xb.bsums[it * 4 + 1]);
                const bsum1 = @as(i32, xb.bsums[it * 4 + 2]) + @as(i32, xb.bsums[it * 4 + 3]);
                sum_m[t] += sm0.m * bsum0 + sm1.m * bsum1;
            }
        }

        inline for (0..N) |t| {
            const xd = x_ptrs[t][b].d;
            acc[t] += d * xd * @as(f32, @floatFromInt(sum_d[t])) -
                dmin * xd * @as(f32, @floatFromInt(sum_m[t]));
        }
    }
    out.* = acc;
}

/// Parameterized N-token SIMD Q6_K x Q8_K dot product (N = 1, 2, 4)
pub fn vecDotQ6_K_Q8_K_N(
    comptime N: usize,
    w_ptr: [*]const u8,
    x_ptrs: [N][*]const BlockQ8_K,
    nb: usize,
    out: *[N]f32,
) void {
    const V16u8 = @Vector(16, u8);
    const V16i8 = @Vector(16, i8);
    const V16i32 = @Vector(16, i32);
    const mask0f: V16u8 = @splat(0x0F);
    const mask03: V16u8 = @splat(0x03);
    const bias32: V16i32 = @splat(32);

    var acc = [_]f32{0.0} ** N;
    const blocks: [*]const BlockQ6_K = @ptrCast(@alignCast(w_ptr));

    for (0..nb) |b| {
        const blk = &blocks[b];
        const d: f32 = @floatCast(blk.d);
        var blk_sum = [_]i32{0} ** N;

        inline for (0..2) |half| {
            const ql = blk.ql[half * 64 ..][0..64];
            const qh = blk.qh[half * 32 ..][0..32];
            const sc = blk.scales[half * 8 ..][0..8];

            inline for (0..2) |sub| {
                const l_off = sub * 16;
                const is = sub;
                const ql0: V16u8 = ql[l_off ..][0..16].*;
                const ql32: V16u8 = ql[l_off + 32 ..][0..16].*;
                const qh0: V16u8 = qh[l_off ..][0..16].*;

                const q1: V16i32 = @as(V16i32, @intCast((ql0 & mask0f) | ((qh0 & mask03) << @as(V16u8, @splat(4))))) - bias32;
                const q2: V16i32 = @as(V16i32, @intCast((ql32 & mask0f) | (((qh0 >> @as(V16u8, @splat(2))) & mask03) << @as(V16u8, @splat(4))))) - bias32;
                const q3: V16i32 = @as(V16i32, @intCast((ql0 >> @as(V16u8, @splat(4))) | (((qh0 >> @as(V16u8, @splat(4))) & mask03) << @as(V16u8, @splat(4))))) - bias32;
                const q4: V16i32 = @as(V16i32, @intCast((ql32 >> @as(V16u8, @splat(4))) | (((qh0 >> @as(V16u8, @splat(6))) & mask03) << @as(V16u8, @splat(4))))) - bias32;

                const s0: i32 = @intCast(sc[is + 0]);
                const s2: i32 = @intCast(sc[is + 2]);
                const s4: i32 = @intCast(sc[is + 4]);
                const s6: i32 = @intCast(sc[is + 6]);

                inline for (0..N) |t| {
                    const xh = x_ptrs[t][b].qs[half * 128 ..][0..128];
                    const x0: V16i32 = @intCast(@as(V16i8, xh[l_off + 0 ..][0..16].*));
                    const x1: V16i32 = @intCast(@as(V16i8, xh[l_off + 32 ..][0..16].*));
                    const x2: V16i32 = @intCast(@as(V16i8, xh[l_off + 64 ..][0..16].*));
                    const x3: V16i32 = @intCast(@as(V16i8, xh[l_off + 96 ..][0..16].*));

                    blk_sum[t] += s0 * @reduce(.Add, q1 * x0) +
                        s2 * @reduce(.Add, q2 * x1) +
                        s4 * @reduce(.Add, q3 * x2) +
                        s6 * @reduce(.Add, q4 * x3);
                }
            }
        }

        inline for (0..N) |t| {
            acc[t] += d * x_ptrs[t][b].d * @as(f32, @floatFromInt(blk_sum[t]));
        }
    }
    out.* = acc;
}

/// Parameterized N-token SIMD Q5_K x Q8_K dot product (N = 1, 2)
pub fn vecDotQ5_K_Q8_K_N(
    comptime N: usize,
    w_ptr: [*]const u8,
    x_ptrs: [N][*]const BlockQ8_K,
    nb: usize,
    out: *[N]f32,
) void {
    const V32u8 = @Vector(32, u8);
    const V32i8 = @Vector(32, i8);
    const V32i32 = @Vector(32, i32);
    const mask0f: V32u8 = @splat(0x0F);
    const mask01: V32u8 = @splat(0x01);

    var acc = [_]f32{0.0} ** N;
    const blocks: [*]const BlockQ5_K = @ptrCast(@alignCast(w_ptr));

    for (0..nb) |b| {
        const blk = &blocks[b];
        const d: f32 = @floatCast(blk.d);
        const dmin: f32 = @floatCast(blk.dmin);
        const qh: V32u8 = blk.qh[0..32].*;

        var sum_d = [_]i32{0} ** N;
        var sum_m = [_]i32{0} ** N;

        inline for (0..4) |it| {
            const sm0 = getScaleMinK4(it * 2, &blk.scales);
            const sm1 = getScaleMinK4(it * 2 + 1, &blk.scales);
            const q_bytes: V32u8 = blk.qs[it * 32 ..][0..32].*;

            const hm0: V32u8 = ((qh >> @as(V32u8, @splat(@intCast(it * 2)))) & mask01) << @as(V32u8, @splat(4));
            const hm1: V32u8 = ((qh >> @as(V32u8, @splat(@intCast(it * 2 + 1)))) & mask01) << @as(V32u8, @splat(4));

            const w0: V32i32 = @intCast((q_bytes & mask0f) | hm0);
            const w1: V32i32 = @intCast((q_bytes >> @as(V32u8, @splat(4))) | hm1);

            inline for (0..N) |t| {
                const xb = &x_ptrs[t][b];
                const q8_0: V32i32 = @intCast(@as(V32i8, xb.qs[it * 64 ..][0..32].*));
                const q8_1: V32i32 = @intCast(@as(V32i8, xb.qs[it * 64 + 32 ..][0..32].*));

                sum_d[t] += sm0.sc * @reduce(.Add, w0 * q8_0) + sm1.sc * @reduce(.Add, w1 * q8_1);

                const bsum0 = @as(i32, xb.bsums[it * 4 + 0]) + @as(i32, xb.bsums[it * 4 + 1]);
                const bsum1 = @as(i32, xb.bsums[it * 4 + 2]) + @as(i32, xb.bsums[it * 4 + 3]);
                sum_m[t] += sm0.m * bsum0 + sm1.m * bsum1;
            }
        }

        inline for (0..N) |t| {
            const xd = x_ptrs[t][b].d;
            acc[t] += d * xd * @as(f32, @floatFromInt(sum_d[t])) -
                dmin * xd * @as(f32, @floatFromInt(sum_m[t]));
        }
    }
    out.* = acc;
}
