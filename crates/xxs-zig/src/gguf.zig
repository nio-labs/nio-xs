const std = @import("std");

pub const TensorInfo = struct {
    name: []const u8,
    n_dims: u32,
    dims: [4]u64,
    dtype: u32,
    offset: u64,
};

pub const ModelConfig = struct {
    n_layers: usize = 12,
    dim: usize = 576,
    hidden_dim: usize = 1536,
    n_heads: usize = 9,
    n_kv_heads: usize = 3,
    head_dim: usize = 64,
    vocab_size: usize = 49152,
    context_length: usize = 8192,
    rope_freq_base: f32 = 100000.0,
    rms_eps: f32 = 1e-5,
    bos_id: u32 = 1,
    eos_id: u32 = 2,
};

pub const GgufFile = struct {
    mmap: []align(std.mem.page_size) const u8,
    data_offset: usize,
    cfg: ModelConfig,
    tokens: [][]const u8,
    token_types: []i32,
    merges: [][]const u8,
    tensors: std.StringHashMap(TensorInfo),
    allocator: std.mem.Allocator,

    pub fn open(allocator: std.mem.Allocator, path: []const u8) !GgufFile {
        const file = try std.fs.cwd().openFile(path, .{});
        defer file.close();
        const size = (try file.stat()).size;
        const ptr = try std.posix.mmap(
            null,
            size,
            std.posix.PROT.READ,
            .{ .TYPE = .SHARED },
            file.handle,
            0,
        );
        errdefer std.posix.munmap(ptr);

        var pos: usize = 0;
        if (!std.mem.eql(u8, ptr[0..4], "GGUF")) return error.InvalidGgufMagic;
        pos += 4;
        const version = readInt(u32, ptr, &pos);
        if (version < 2 or version > 3) return error.UnsupportedGgufVersion;
        const n_tensors = readInt(u64, ptr, &pos);
        const n_kv = readInt(u64, ptr, &pos);

        var cfg = ModelConfig{};
        var tokens: [][]const u8 = &.{};
        var token_types: []i32 = &.{};
        var merges: [][]const u8 = &.{};

        for (0..n_kv) |_| {
            const key = readStr(ptr, &pos);
            const vtype = readInt(u32, ptr, &pos);
            if (std.mem.eql(u8, key, "llama.block_count")) {
                cfg.n_layers = @intCast(try readScalarU64(ptr, &pos, vtype));
            } else if (std.mem.eql(u8, key, "llama.embedding_length")) {
                cfg.dim = @intCast(try readScalarU64(ptr, &pos, vtype));
            } else if (std.mem.eql(u8, key, "llama.feed_forward_length")) {
                cfg.hidden_dim = @intCast(try readScalarU64(ptr, &pos, vtype));
            } else if (std.mem.eql(u8, key, "llama.attention.head_count")) {
                cfg.n_heads = @intCast(try readScalarU64(ptr, &pos, vtype));
            } else if (std.mem.eql(u8, key, "llama.attention.head_count_kv")) {
                cfg.n_kv_heads = @intCast(try readScalarU64(ptr, &pos, vtype));
            } else if (std.mem.eql(u8, key, "llama.attention.key_length")) {
                cfg.head_dim = @intCast(try readScalarU64(ptr, &pos, vtype));
            } else if (std.mem.eql(u8, key, "llama.vocab_size")) {
                cfg.vocab_size = @intCast(try readScalarU64(ptr, &pos, vtype));
            } else if (std.mem.eql(u8, key, "llama.context_length")) {
                cfg.context_length = @intCast(try readScalarU64(ptr, &pos, vtype));
            } else if (std.mem.eql(u8, key, "llama.rope.freq_base")) {
                cfg.rope_freq_base = try readScalarF32(ptr, &pos, vtype);
            } else if (std.mem.eql(u8, key, "llama.attention.layer_norm_rms_epsilon")) {
                cfg.rms_eps = try readScalarF32(ptr, &pos, vtype);
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.bos_token_id")) {
                cfg.bos_id = @intCast(try readScalarU64(ptr, &pos, vtype));
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.eos_token_id")) {
                cfg.eos_id = @intCast(try readScalarU64(ptr, &pos, vtype));
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.tokens") and vtype == 9) {
                const et = readInt(u32, ptr, &pos);
                const cnt: usize = @intCast(readInt(u64, ptr, &pos));
                if (et != 8) return error.InvalidTokensArray;
                tokens = try allocator.alloc([]const u8, cnt);
                for (0..cnt) |i| {
                    tokens[i] = readStr(ptr, &pos);
                }
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.token_type") and vtype == 9) {
                const et = readInt(u32, ptr, &pos);
                const cnt: usize = @intCast(readInt(u64, ptr, &pos));
                if (et != 5 and et != 4) return error.InvalidTokenTypeArray;
                token_types = try allocator.alloc(i32, cnt);
                for (0..cnt) |i| {
                    token_types[i] = readInt(i32, ptr, &pos);
                }
            } else if (std.mem.eql(u8, key, "tokenizer.ggml.merges") and vtype == 9) {
                const et = readInt(u32, ptr, &pos);
                const cnt: usize = @intCast(readInt(u64, ptr, &pos));
                if (et != 8) return error.InvalidMergesArray;
                merges = try allocator.alloc([]const u8, cnt);
                for (0..cnt) |i| {
                    merges[i] = readStr(ptr, &pos);
                }
            } else {
                try skipValue(ptr, &pos, vtype);
            }
        }

        if (tokens.len > 0 and cfg.vocab_size != tokens.len) {
            cfg.vocab_size = tokens.len;
        }

        var tensors = std.StringHashMap(TensorInfo).init(allocator);
        try tensors.ensureTotalCapacity(@intCast(n_tensors));
        for (0..n_tensors) |_| {
            const name = readStr(ptr, &pos);
            const n_dims = readInt(u32, ptr, &pos);
            var dims = [4]u64{ 1, 1, 1, 1 };
            for (0..n_dims) |d| {
                const val = readInt(u64, ptr, &pos);
                if (d < 4) dims[d] = val;
            }
            const dtype = readInt(u32, ptr, &pos);
            const offset = readInt(u64, ptr, &pos);
            try tensors.put(name, .{
                .name = name,
                .n_dims = n_dims,
                .dims = dims,
                .dtype = dtype,
                .offset = offset,
            });
        }

        const align_val: usize = 32;
        const data_offset = (pos + align_val - 1) & ~(align_val - 1);

        return .{
            .mmap = ptr,
            .data_offset = data_offset,
            .cfg = cfg,
            .tokens = tokens,
            .token_types = token_types,
            .merges = merges,
            .tensors = tensors,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *GgufFile) void {
        self.tensors.deinit();
        if (self.tokens.len > 0) self.allocator.free(self.tokens);
        if (self.token_types.len > 0) self.allocator.free(self.token_types);
        if (self.merges.len > 0) self.allocator.free(self.merges);
        std.posix.munmap(self.mmap);
    }

    pub fn tensorBytes(self: *const GgufFile, name: []const u8) !struct { ptr: [*]const u8, info: TensorInfo } {
        const info = self.tensors.get(name) orelse return error.MissingTensor;
        const off = self.data_offset + @as(usize, @intCast(info.offset));
        return .{ .ptr = self.mmap.ptr + off, .info = info };
    }
};

fn readInt(comptime T: type, buf: []const u8, pos: *usize) T {
    const size = @sizeOf(T);
    const val = std.mem.readInt(T, buf[pos.*..][0..size], .little);
    pos.* += size;
    return val;
}

fn readStr(buf: []const u8, pos: *usize) []const u8 {
    const len: usize = @intCast(readInt(u64, buf, pos));
    const s = buf[pos.* .. pos.* + len];
    pos.* += len;
    return s;
}

fn readScalarU64(buf: []const u8, pos: *usize, vtype: u32) !u64 {
    return switch (vtype) {
        0, 1, 7 => readInt(u8, buf, pos),
        2, 3 => readInt(u16, buf, pos),
        4, 5 => readInt(u32, buf, pos),
        10, 11 => readInt(u64, buf, pos),
        else => error.UnexpectedGgufType,
    };
}

fn readScalarF32(buf: []const u8, pos: *usize, vtype: u32) !f32 {
    return switch (vtype) {
        6 => @bitCast(readInt(u32, buf, pos)),
        12 => @floatCast(@as(f64, @bitCast(readInt(u64, buf, pos)))),
        else => error.UnexpectedGgufType,
    };
}

fn skipValue(buf: []const u8, pos: *usize, vtype: u32) !void {
    switch (vtype) {
        0, 1, 7 => pos.* += 1,
        2, 3 => pos.* += 2,
        4, 5, 6 => pos.* += 4,
        10, 11, 12 => pos.* += 8,
        8 => _ = readStr(buf, pos),
        9 => {
            const et = readInt(u32, buf, pos);
            const cnt: usize = @intCast(readInt(u64, buf, pos));
            for (0..cnt) |_| try skipValue(buf, pos, et);
        },
        else => return error.InvalidGgufValueType,
    }
}
