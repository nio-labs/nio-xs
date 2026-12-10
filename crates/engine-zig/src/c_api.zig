const std = @import("std");
const MmapStreamer = @import("mmap_streamer.zig").MmapStreamer;
const quant = @import("quant.zig");

pub export fn nio_engine_open(path_c: [*:0]const u8, window_layers: u32) ?*anyopaque {
    const path = std.mem.span(path_c);
    const allocator = std.heap.page_allocator;

    const streamer = allocator.create(MmapStreamer) catch return null;
    streamer.* = MmapStreamer.init(allocator, path, window_layers) catch {
        allocator.destroy(streamer);
        return null;
    };

    return @ptrCast(streamer);
}

pub export fn nio_engine_get_block_count(ctx: ?*anyopaque) u32 {
    if (ctx == null) return 0;
    const streamer: *MmapStreamer = @ptrCast(@alignCast(ctx.?));
    return streamer.gguf.metadata.block_count;
}

pub export fn nio_engine_get_embedding_length(ctx: ?*anyopaque) u64 {
    if (ctx == null) return 0;
    const streamer: *MmapStreamer = @ptrCast(@alignCast(ctx.?));
    return streamer.gguf.metadata.embedding_length;
}

pub export fn nio_engine_step_layer(ctx: ?*anyopaque, layer_idx: u32) void {
    if (ctx == null) return;
    const streamer: *MmapStreamer = @ptrCast(@alignCast(ctx.?));
    streamer.stepLayer(layer_idx);
}

pub export fn nio_engine_deinit(ctx: ?*anyopaque) void {
    if (ctx == null) return;
    const streamer: *MmapStreamer = @ptrCast(@alignCast(ctx.?));
    const allocator = streamer.gguf.allocator;
    streamer.deinit();
    allocator.destroy(streamer);
}

pub export fn nio_zig_vec_dot_q4_k_q8_k(
    w_ptr: [*]const u8,
    x_ptr: [*]const quant.BlockQ8_K,
    nb: usize,
) f32 {
    var out: [1]f32 = undefined;
    quant.vecDotQ4_K_Q8_K_N(1, w_ptr, .{x_ptr}, nb, &out);
    return out[0];
}

pub export fn nio_zig_vec_dot_q4_k_q8_k_2tok(
    w_ptr: [*]const u8,
    x0_ptr: [*]const quant.BlockQ8_K,
    x1_ptr: [*]const quant.BlockQ8_K,
    nb: usize,
    out0: *f32,
    out1: *f32,
) void {
    var out: [2]f32 = undefined;
    quant.vecDotQ4_K_Q8_K_N(2, w_ptr, .{ x0_ptr, x1_ptr }, nb, &out);
    out0.* = out[0];
    out1.* = out[1];
}

pub export fn nio_zig_vec_dot_q4_k_q8_k_4tok(
    w_ptr: [*]const u8,
    x0_ptr: [*]const quant.BlockQ8_K,
    x1_ptr: [*]const quant.BlockQ8_K,
    x2_ptr: [*]const quant.BlockQ8_K,
    x3_ptr: [*]const quant.BlockQ8_K,
    nb: usize,
    out4: [*]f32,
) void {
    var out: [4]f32 = undefined;
    quant.vecDotQ4_K_Q8_K_N(4, w_ptr, .{ x0_ptr, x1_ptr, x2_ptr, x3_ptr }, nb, &out);
    out4[0] = out[0];
    out4[1] = out[1];
    out4[2] = out[2];
    out4[3] = out[3];
}

pub export fn nio_zig_vec_dot_q6_k_q8_k(
    w_ptr: [*]const u8,
    x_ptr: [*]const quant.BlockQ8_K,
    nb: usize,
) f32 {
    var out: [1]f32 = undefined;
    quant.vecDotQ6_K_Q8_K_N(1, w_ptr, .{x_ptr}, nb, &out);
    return out[0];
}

pub export fn nio_zig_vec_dot_q6_k_q8_k_2tok(
    w_ptr: [*]const u8,
    x0_ptr: [*]const quant.BlockQ8_K,
    x1_ptr: [*]const quant.BlockQ8_K,
    nb: usize,
    out0: *f32,
    out1: *f32,
) void {
    var out: [2]f32 = undefined;
    quant.vecDotQ6_K_Q8_K_N(2, w_ptr, .{ x0_ptr, x1_ptr }, nb, &out);
    out0.* = out[0];
    out1.* = out[1];
}

pub export fn nio_zig_vec_dot_q6_k_q8_k_4tok(
    w_ptr: [*]const u8,
    x0_ptr: [*]const quant.BlockQ8_K,
    x1_ptr: [*]const quant.BlockQ8_K,
    x2_ptr: [*]const quant.BlockQ8_K,
    x3_ptr: [*]const quant.BlockQ8_K,
    nb: usize,
    out4: [*]f32,
) void {
    var out: [4]f32 = undefined;
    quant.vecDotQ6_K_Q8_K_N(4, w_ptr, .{ x0_ptr, x1_ptr, x2_ptr, x3_ptr }, nb, &out);
    out4[0] = out[0];
    out4[1] = out[1];
    out4[2] = out[2];
    out4[3] = out[3];
}

pub export fn nio_zig_vec_dot_q5_k_q8_k(
    w_ptr: [*]const u8,
    x_ptr: [*]const quant.BlockQ8_K,
    nb: usize,
) f32 {
    var out: [1]f32 = undefined;
    quant.vecDotQ5_K_Q8_K_N(1, w_ptr, .{x_ptr}, nb, &out);
    return out[0];
}

pub export fn nio_zig_vec_dot_q5_k_q8_k_2tok(
    w_ptr: [*]const u8,
    x0_ptr: [*]const quant.BlockQ8_K,
    x1_ptr: [*]const quant.BlockQ8_K,
    nb: usize,
    out0: *f32,
    out1: *f32,
) void {
    var out: [2]f32 = undefined;
    quant.vecDotQ5_K_Q8_K_N(2, w_ptr, .{ x0_ptr, x1_ptr }, nb, &out);
    out0.* = out[0];
    out1.* = out[1];
}
