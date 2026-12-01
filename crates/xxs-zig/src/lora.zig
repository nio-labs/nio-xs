const std = @import("std");

pub const ProjKind = enum { q, k, v, o, gate, up, down };

pub const LoraPair = struct {
    a_data: []f32,
    b_data: []f32,
    r: usize,
    in_dim: usize,
    out_dim: usize,
    scale: f32,

    pub fn apply(self: *const LoraPair, in_vec: []const f32, out_vec: []f32, tmp: []f32) void {
        if (in_vec.len != self.in_dim or out_vec.len != self.out_dim or tmp.len < self.r) return;
        for (0..self.r) |ri| {
            const row = self.a_data[ri * self.in_dim .. (ri + 1) * self.in_dim];
            var dot: f32 = 0.0;
            for (0..self.in_dim) |j| dot += row[j] * in_vec[j];
            tmp[ri] = dot * self.scale;
        }
        for (0..self.out_dim) |oi| {
            const row = self.b_data[oi * self.r .. (oi + 1) * self.r];
            var dot: f32 = 0.0;
            for (0..self.r) |ri| dot += row[ri] * tmp[ri];
            out_vec[oi] += dot;
        }
    }
};

pub const LayerLoras = struct {
    q: ?LoraPair = null,
    k: ?LoraPair = null,
    v: ?LoraPair = null,
    o: ?LoraPair = null,
    gate: ?LoraPair = null,
    up: ?LoraPair = null,
    down: ?LoraPair = null,
};

pub const LoraAdapter = struct {
    allocator: std.mem.Allocator,
    layers: []LayerLoras,
    max_r: usize,

    pub fn load(allocator: std.mem.Allocator, dir: []const u8, n_layers: usize) !LoraAdapter {
        const cfg_path = try std.fs.path.join(allocator, &.{ dir, "adapter_config.json" });
        defer allocator.free(cfg_path);
        const st_path = try std.fs.path.join(allocator, &.{ dir, "adapter_model.safetensors" });
        defer allocator.free(st_path);

        var r_cfg: usize = 8;
        var alpha_cfg: f32 = 16.0;
        if (std.fs.cwd().readFileAlloc(allocator, cfg_path, 1024 * 1024)) |cfg_bytes| {
            defer allocator.free(cfg_bytes);
            if (std.json.parseFromSlice(std.json.Value, allocator, cfg_bytes, .{})) |parsed| {
                defer parsed.deinit();
                if (parsed.value == .object) {
                    if (parsed.value.object.get("r")) |rv| {
                        if (rv == .integer and rv.integer > 0) r_cfg = @intCast(rv.integer);
                    }
                    if (parsed.value.object.get("lora_alpha")) |av| {
                        switch (av) {
                            .integer => alpha_cfg = @floatFromInt(av.integer),
                            .float => alpha_cfg = @floatCast(av.float),
                            else => {},
                        }
                    }
                }
            } else |_| {}
        } else |_| {}

        const st_bytes = try std.fs.cwd().readFileAlloc(allocator, st_path, 512 * 1024 * 1024);
        defer allocator.free(st_bytes);
        if (st_bytes.len < 8) return error.InvalidSafetensors;

        const hdr_len: usize = @intCast(std.mem.readInt(u64, st_bytes[0..8], .little));
        if (8 + hdr_len > st_bytes.len) return error.InvalidSafetensors;
        const hdr_json = st_bytes[8 .. 8 + hdr_len];
        const data_base = st_bytes[8 + hdr_len ..];

        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, hdr_json, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidSafetensors;

        const layers = try allocator.alloc(LayerLoras, n_layers);
        @memset(layers, .{});
        errdefer allocator.free(layers);

        const RawTensor = struct {
            data: []f32,
            d0: usize,
            d1: usize,
        };
        var a_map = std.StringHashMap(RawTensor).init(allocator);
        defer a_map.deinit();
        var b_map = std.StringHashMap(RawTensor).init(allocator);
        defer b_map.deinit();

        var it = parsed.value.object.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            if (entry.value_ptr.* != .object) continue;
            const obj = entry.value_ptr.object;

            const dtype_val = obj.get("dtype") orelse continue;
            const shape_val = obj.get("shape") orelse continue;
            const off_val = obj.get("data_offsets") orelse continue;
            if (dtype_val != .string or shape_val != .array or off_val != .array) continue;
            if (shape_val.array.items.len != 2 or off_val.array.items.len != 2) continue;

            const d0: usize = @intCast(shape_val.array.items[0].integer);
            const d1: usize = @intCast(shape_val.array.items[1].integer);
            const s0: usize = @intCast(off_val.array.items[0].integer);
            const s1: usize = @intCast(off_val.array.items[1].integer);
            if (s1 > data_base.len or s0 > s1) continue;

            const f32_buf = try decodeToF32(allocator, dtype_val.string, data_base[s0..s1], d0 * d1);
            if (std.mem.indexOf(u8, name, ".lora_A.") != null) {
                try a_map.put(name, .{ .data = f32_buf, .d0 = d0, .d1 = d1 });
            } else if (std.mem.indexOf(u8, name, ".lora_B.") != null) {
                try b_map.put(name, .{ .data = f32_buf, .d0 = d0, .d1 = d1 });
            } else {
                allocator.free(f32_buf);
            }
        }

        const scale = alpha_cfg / @as(f32, @floatFromInt(r_cfg));
        var max_r: usize = r_cfg;

        var ait = a_map.iterator();
        while (ait.next()) |a_ent| {
            const a_name = a_ent.key_ptr.*;
            const a_t = a_ent.value_ptr.*;
            const b_name = try std.mem.replaceOwned(u8, allocator, a_name, ".lora_A.", ".lora_B.");
            defer allocator.free(b_name);

            const b_t = b_map.get(b_name) orelse {
                allocator.free(a_t.data);
                continue;
            };

            const layer_idx = parseLayerIndex(a_name) orelse {
                allocator.free(a_t.data);
                continue;
            };
            if (layer_idx >= n_layers) {
                allocator.free(a_t.data);
                continue;
            }
            const proj = parseProjKind(a_name) orelse {
                allocator.free(a_t.data);
                continue;
            };

            if (a_t.d0 > max_r) max_r = a_t.d0;
            const pair = LoraPair{
                .a_data = a_t.data,
                .b_data = b_t.data,
                .r = a_t.d0,
                .in_dim = a_t.d1,
                .out_dim = b_t.d0,
                .scale = scale,
            };
            switch (proj) {
                .q => layers[layer_idx].q = pair,
                .k => layers[layer_idx].k = pair,
                .v => layers[layer_idx].v = pair,
                .o => layers[layer_idx].o = pair,
                .gate => layers[layer_idx].gate = pair,
                .up => layers[layer_idx].up = pair,
                .down => layers[layer_idx].down = pair,
            }
        }

        return .{
            .allocator = allocator,
            .layers = layers,
            .max_r = max_r,
        };
    }

    pub fn deinit(self: *LoraAdapter) void {
        for (self.layers) |ll| {
            inline for (.{ ll.q, ll.k, ll.v, ll.o, ll.gate, ll.up, ll.down }) |maybe_p| {
                if (maybe_p) |p| {
                    self.allocator.free(p.a_data);
                    self.allocator.free(p.b_data);
                }
            }
        }
        self.allocator.free(self.layers);
    }
};

fn parseLayerIndex(name: []const u8) ?usize {
    const marker = "layers.";
    const idx = std.mem.indexOf(u8, name, marker) orelse return null;
    const after = name[idx + marker.len ..];
    const dot = std.mem.indexOfScalar(u8, after, '.') orelse return null;
    return std.fmt.parseInt(usize, after[0..dot], 10) catch null;
}

fn parseProjKind(name: []const u8) ?ProjKind {
    if (std.mem.indexOf(u8, name, ".q_proj.") != null) return .q;
    if (std.mem.indexOf(u8, name, ".k_proj.") != null) return .k;
    if (std.mem.indexOf(u8, name, ".v_proj.") != null) return .v;
    if (std.mem.indexOf(u8, name, ".o_proj.") != null) return .o;
    if (std.mem.indexOf(u8, name, ".gate_proj.") != null) return .gate;
    if (std.mem.indexOf(u8, name, ".up_proj.") != null) return .up;
    if (std.mem.indexOf(u8, name, ".down_proj.") != null) return .down;
    return null;
}

fn decodeToF32(allocator: std.mem.Allocator, dtype: []const u8, raw: []const u8, count: usize) ![]f32 {
    const out = try allocator.alloc(f32, count);
    errdefer allocator.free(out);
    if (std.mem.eql(u8, dtype, "F32")) {
        if (raw.len < count * 4) return error.InvalidSafetensors;
        for (0..count) |i| {
            const bits = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
            out[i] = @bitCast(bits);
        }
    } else if (std.mem.eql(u8, dtype, "BF16")) {
        if (raw.len < count * 2) return error.InvalidSafetensors;
        for (0..count) |i| {
            const b16 = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
            const bits: u32 = @as(u32, b16) << 16;
            out[i] = @bitCast(bits);
        }
    } else if (std.mem.eql(u8, dtype, "F16")) {
        if (raw.len < count * 2) return error.InvalidSafetensors;
        for (0..count) |i| {
            const h: f16 = @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
            out[i] = @floatCast(h);
        }
    } else {
        return error.UnsupportedLoraDtype;
    }
    return out;
}
