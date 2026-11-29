const std = @import("std");

pub fn rowByteSize(dtype: u32, cols: usize) !usize {
    return switch (dtype) {
        0 => cols * 4,
        6 => (cols / 32) * 22,
        8 => (cols / 32) * 34,
        12 => (cols / 256) * 144,
        14 => (cols / 256) * 210,
        else => error.UnsupportedDtype,
    };
}

inline fn readF16(bytes: [*]const u8) f32 {
    const bits = std.mem.readInt(u16, bytes[0..2], .little);
    return @floatCast(@as(f16, @bitCast(bits)));
}

pub fn dequantizeRow(dtype: u32, row_ptr: [*]const u8, out: []f32) !void {
    const n = out.len;
    switch (dtype) {
        0 => {
            const src: [*]const f32 = @ptrCast(@alignCast(row_ptr));
            @memcpy(out, src[0..n]);
        },
        8 => {
            const nb = n / 32;
            for (0..nb) |b| {
                const blk = row_ptr + b * 34;
                const d = readF16(blk);
                const qs: [*]const i8 = @ptrCast(blk + 2);
                const base = b * 32;
                for (0..32) |j| {
                    out[base + j] = d * @as(f32, @floatFromInt(qs[j]));
                }
            }
        },
        6 => {
            const nb = n / 32;
            for (0..nb) |b| {
                const blk = row_ptr + b * 22;
                const d = readF16(blk);
                const qh = std.mem.readInt(u32, (blk + 2)[0..4], .little);
                const qs = blk + 6;
                const base = b * 32;
                for (0..16) |j| {
                    const xh0: i32 = @intCast(((qh >> @intCast(j)) << 4) & 0x10);
                    const xh1: i32 = @intCast(((qh >> @intCast(j + 12)) & 0x10));
                    const x0: i32 = @as(i32, qs[j] & 0x0F) | xh0;
                    const x1: i32 = @as(i32, qs[j] >> 4) | xh1;
                    out[base + j] = d * @as(f32, @floatFromInt(x0 - 16));
                    out[base + j + 16] = d * @as(f32, @floatFromInt(x1 - 16));
                }
            }
        },
        else => return error.UnsupportedDtype,
    }
}

pub fn dotRow(dtype: u32, row_ptr: [*]const u8, x: []const f32) f32 {
    const n = x.len;
    return switch (dtype) {
        0 => {
            const src: [*]const f32 = @ptrCast(@alignCast(row_ptr));
            return dotF32(src[0..n], x);
        },
        8 => {
            const nb = n / 32;
            var total: f32 = 0.0;
            for (0..nb) |b| {
                const blk = row_ptr + b * 34;
                const d = readF16(blk);
                const qs: [*]const i8 = @ptrCast(blk + 2);
                const xp = x[b * 32 ..][0..32];
                var sum: f32 = 0.0;
                for (0..32) |j| {
                    sum += @as(f32, @floatFromInt(qs[j])) * xp[j];
                }
                total += d * sum;
            }
            return total;
        },
        6 => {
            const nb = n / 32;
            var total: f32 = 0.0;
            for (0..nb) |b| {
                const blk = row_ptr + b * 22;
                const d = readF16(blk);
                const qh = std.mem.readInt(u32, (blk + 2)[0..4], .little);
                const qs = blk + 6;
                const xp = x[b * 32 ..][0..32];
                var sum: f32 = 0.0;
                for (0..16) |j| {
                    const xh0: i32 = @intCast(((qh >> @intCast(j)) << 4) & 0x10);
                    const xh1: i32 = @intCast(((qh >> @intCast(j + 12)) & 0x10));
                    const x0: i32 = (@as(i32, qs[j] & 0x0F) | xh0) - 16;
                    const x1: i32 = (@as(i32, qs[j] >> 4) | xh1) - 16;
                    sum += @as(f32, @floatFromInt(x0)) * xp[j];
                    sum += @as(f32, @floatFromInt(x1)) * xp[j + 16];
                }
                total += d * sum;
            }
            return total;
        },
        12 => {
            const nb = n / 256;
            var total: f32 = 0.0;
            for (0..nb) |b| {
                const blk = row_ptr + b * 144;
                const d = readF16(blk);
                const dmin = readF16(blk + 2);
                const sc_bytes = blk + 4;
                const qs = blk + 16;
                const xp = x[b * 256 ..][0..256];

                var is: usize = 0;
                var q_off: usize = 0;
                var x_off: usize = 0;
                for (0..4) |_| {
                    const s0 = getScaleMinK4(is, sc_bytes);
                    const s1 = getScaleMinK4(is + 1, sc_bytes);
                    const d0 = d * @as(f32, @floatFromInt(s0.sc));
                    const m0 = dmin * @as(f32, @floatFromInt(s0.m));
                    const d1 = d * @as(f32, @floatFromInt(s1.sc));
                    const m1 = dmin * @as(f32, @floatFromInt(s1.m));

                    var sum0: f32 = 0.0;
                    var xsum0: f32 = 0.0;
                    var sum1: f32 = 0.0;
                    var xsum1: f32 = 0.0;
                    for (0..32) |l| {
                        const qbyte = qs[q_off + l];
                        const xv0 = xp[x_off + l];
                        const xv1 = xp[x_off + 32 + l];
                        sum0 += @as(f32, @floatFromInt(qbyte & 0x0F)) * xv0;
                        xsum0 += xv0;
                        sum1 += @as(f32, @floatFromInt(qbyte >> 4)) * xv1;
                        xsum1 += xv1;
                    }
                    total += (d0 * sum0 - m0 * xsum0) + (d1 * sum1 - m1 * xsum1);
                    is += 2;
                    q_off += 32;
                    x_off += 64;
                }
            }
            return total;
        },
        14 => {
            const nb = n / 256;
            var total: f32 = 0.0;
            for (0..nb) |b| {
                const blk = row_ptr + b * 210;
                const ql_base = blk;
                const qh_base = blk + 128;
                const sc_base: [*]const i8 = @ptrCast(blk + 192);
                const d = readF16(blk + 208);
                const xp = x[b * 256 ..][0..256];

                var blk_sum: f32 = 0.0;
                for (0..2) |half| {
                    const ql = ql_base + half * 64;
                    const qh = qh_base + half * 32;
                    const sc = sc_base + half * 8;
                    const xh = xp[half * 128 ..][0..128];
                    for (0..32) |l| {
                        const is = l / 16;
                        const q1: i32 = @as(i32, (ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const q2: i32 = @as(i32, (ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const q3: i32 = @as(i32, (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const q4: i32 = @as(i32, (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;

                        blk_sum += @as(f32, @floatFromInt(@as(i32, sc[is + 0]) * q1)) * xh[l + 0];
                        blk_sum += @as(f32, @floatFromInt(@as(i32, sc[is + 2]) * q2)) * xh[l + 32];
                        blk_sum += @as(f32, @floatFromInt(@as(i32, sc[is + 4]) * q3)) * xh[l + 64];
                        blk_sum += @as(f32, @floatFromInt(@as(i32, sc[is + 6]) * q4)) * xh[l + 96];
                    }
                }
                total += d * blk_sum;
            }
            return total;
        },
        else => 0.0,
    };
}

inline fn getScaleMinK4(j: usize, q: [*]const u8) struct { sc: u8, m: u8 } {
    if (j < 4) {
        return .{ .sc = q[j] & 63, .m = q[j + 4] & 63 };
    } else {
        return .{
            .sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            .m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        };
    }
}

const MatmulJob = struct {
    dtype: u32 = 0,
    weight_ptr: [*]const u8 = undefined,
    rbytes: usize = 0,
    rows: usize = 0,
    x: []const f32 = &.{},
    out: []f32 = &.{},
};

pub const MatmulPool = struct {
    threads: []std.Thread,
    n_workers: usize,
    job: MatmulJob = .{},
    seq: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    done: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator) !*MatmulPool {
        const cpus = std.Thread.getCpuCount() catch 4;
        const total = @min(cpus, 4);
        const n_workers = if (total > 1) total - 1 else 0;
        const self = try allocator.create(MatmulPool);
        self.* = .{
            .threads = try allocator.alloc(std.Thread, n_workers),
            .n_workers = n_workers,
            .allocator = allocator,
        };
        for (0..n_workers) |wid| {
            self.threads[wid] = try std.Thread.spawn(.{}, workerLoop, .{ self, wid + 1 });
        }
        return self;
    }

    pub fn deinit(self: *MatmulPool) void {
        self.stop.store(true, .release);
        _ = self.seq.fetchAdd(1, .release);
        for (self.threads) |t| t.join();
        self.allocator.free(self.threads);
        self.allocator.destroy(self);
    }

    fn workerLoop(self: *MatmulPool, tid: usize) void {
        var last_seq: usize = 0;
        const total_threads = self.n_workers + 1;
        while (true) {
            var cur = self.seq.load(.acquire);
            while (cur == last_seq) {
                if (self.stop.load(.acquire)) return;
                std.atomic.spinLoopHint();
                cur = self.seq.load(.acquire);
            }
            if (self.stop.load(.acquire)) return;
            last_seq = cur;
            runSlice(&self.job, tid, total_threads);
            _ = self.done.fetchAdd(1, .release);
        }
    }

    fn runSlice(job: *const MatmulJob, tid: usize, total_threads: usize) void {
        const rows = job.rows;
        const start = (rows * tid) / total_threads;
        const end = (rows * (tid + 1)) / total_threads;
        for (start..end) |r| {
            job.out[r] = dotRow(job.dtype, job.weight_ptr + r * job.rbytes, job.x);
        }
    }

    pub fn matmul(
        self: *MatmulPool,
        dtype: u32,
        weight_ptr: [*]const u8,
        rows: usize,
        cols: usize,
        x: []const f32,
        out: []f32,
    ) !void {
        const rbytes = try rowByteSize(dtype, cols);
        if (self.n_workers == 0 or rows < 256) {
            for (0..rows) |r| {
                out[r] = dotRow(dtype, weight_ptr + r * rbytes, x);
            }
            return;
        }
        self.job = .{
            .dtype = dtype,
            .weight_ptr = weight_ptr,
            .rbytes = rbytes,
            .rows = rows,
            .x = x,
            .out = out,
        };
        self.done.store(0, .release);
        _ = self.seq.fetchAdd(1, .release);
        runSlice(&self.job, 0, self.n_workers + 1);
        while (self.done.load(.acquire) < self.n_workers) {
            std.atomic.spinLoopHint();
        }
    }
};

pub fn matmul(
    dtype: u32,
    weight_ptr: [*]const u8,
    rows: usize,
    cols: usize,
    x: []const f32,
    out: []f32,
) !void {
    const rbytes = try rowByteSize(dtype, cols);
    for (0..rows) |r| {
        out[r] = dotRow(dtype, weight_ptr + r * rbytes, x);
    }
}

pub inline fn dotF32(a: []const f32, b: []const f32) f32 {
    const Vec8 = @Vector(8, f32);
    var acc: Vec8 = @splat(0.0);
    const n = a.len;
    const n_vec = n - (n % 8);
    var i: usize = 0;
    while (i < n_vec) : (i += 8) {
        const va: Vec8 = a[i..][0..8].*;
        const vb: Vec8 = b[i..][0..8].*;
        acc += va * vb;
    }
    var sum: f32 = @reduce(.Add, acc);
    while (i < n) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}
