const std = @import("std");

pub const SpecialToken = struct {
    text: []const u8,
    id: u32,
};

pub const BpeTokenizer = struct {
    tokens: [][]const u8,
    vocab: std.StringHashMap(u32),
    merges: std.StringHashMap(u32),
    specials: std.ArrayList(SpecialToken),
    byte_to_gpt2: [256][]const u8,
    byte_buf: []u8,
    allocator: std.mem.Allocator,

    pub fn init(
        allocator: std.mem.Allocator,
        tokens: [][]const u8,
        token_types: []const i32,
        merges_list: [][]const u8,
    ) !BpeTokenizer {
        var vocab = std.StringHashMap(u32).init(allocator);
        try vocab.ensureTotalCapacity(@intCast(tokens.len));
        var specials = std.ArrayList(SpecialToken).init(allocator);

        for (tokens, 0..) |tok, idx| {
            const id: u32 = @intCast(idx);
            try vocab.put(tok, id);
            if (idx < token_types.len and token_types[idx] == 3) {
                try specials.append(.{ .text = tok, .id = id });
            }
        }

        // Sort specials longest-first for greedy matching
        std.mem.sort(SpecialToken, specials.items, {}, struct {
            fn cmp(_: void, a: SpecialToken, b: SpecialToken) bool {
                return a.text.len > b.text.len;
            }
        }.cmp);

        var merges = std.StringHashMap(u32).init(allocator);
        try merges.ensureTotalCapacity(@intCast(merges_list.len));
        for (merges_list, 0..) |m, rank| {
            try merges.put(m, @intCast(rank));
        }

        var byte_buf = try allocator.alloc(u8, 512);
        var bpos: usize = 0;
        var byte_to_gpt2: [256][]const u8 = undefined;
        var next_cp: u21 = 256;
        for (0..256) |b| {
            const is_direct = (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255);
            const cp: u21 = if (is_direct) @intCast(b) else blk: {
                const c = next_cp;
                next_cp += 1;
                break :blk c;
            };
            const n = try std.unicode.utf8Encode(cp, byte_buf[bpos..][0..4]);
            byte_to_gpt2[b] = byte_buf[bpos .. bpos + n];
            bpos += n;
        }

        return .{
            .tokens = tokens,
            .vocab = vocab,
            .merges = merges,
            .specials = specials,
            .byte_to_gpt2 = byte_to_gpt2,
            .byte_buf = byte_buf,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *BpeTokenizer) void {
        self.vocab.deinit();
        self.merges.deinit();
        self.specials.deinit();
        self.allocator.free(self.byte_buf);
    }

    pub fn encode(self: *const BpeTokenizer, text: []const u8, out: *std.ArrayList(u32)) !void {
        var i: usize = 0;
        var chunk_start: usize = 0;
        while (i < text.len) {
            var matched_special: ?SpecialToken = null;
            for (self.specials.items) |sp| {
                if (sp.text.len > 0 and i + sp.text.len <= text.len and std.mem.eql(u8, text[i .. i + sp.text.len], sp.text)) {
                    matched_special = sp;
                    break;
                }
            }
            if (matched_special) |sp| {
                if (i > chunk_start) {
                    try self.encodePlain(text[chunk_start..i], out);
                }
                try out.append(sp.id);
                i += sp.text.len;
                chunk_start = i;
            } else {
                i += 1;
            }
        }
        if (chunk_start < text.len) {
            try self.encodePlain(text[chunk_start..], out);
        }
    }

    fn encodePlain(self: *const BpeTokenizer, text: []const u8, out: *std.ArrayList(u32)) !void {
        // Pre-tokenize into simple word/whitespace/punctuation pieces
        var pos: usize = 0;
        while (pos < text.len) {
            const start = pos;
            if (text[pos] == '\n' or text[pos] == '\r') {
                pos += 1;
            } else {
                if (text[pos] == ' ') pos += 1;
                if (pos < text.len and isWordChar(text[pos])) {
                    while (pos < text.len and isWordChar(text[pos])) : (pos += 1) {}
                } else if (pos < text.len and text[pos] != ' ' and text[pos] != '\n' and text[pos] != '\r') {
                    while (pos < text.len and !isWordChar(text[pos]) and text[pos] != ' ' and text[pos] != '\n' and text[pos] != '\r') : (pos += 1) {}
                }
            }
            if (pos == start) pos += 1;
            try self.encodePiece(text[start..pos], out);
        }
    }

    inline fn isWordChar(c: u8) bool {
        return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_' or c >= 0x80;
    }

    fn encodePiece(self: *const BpeTokenizer, piece: []const u8, out: *std.ArrayList(u32)) !void {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const aa = arena.allocator();

        var syms = std.ArrayList([]const u8).init(aa);
        for (piece) |b| {
            try syms.append(self.byte_to_gpt2[b]);
        }

        while (syms.items.len > 1) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_idx: ?usize = null;

            for (0..syms.items.len - 1) |j| {
                const pair = try std.fmt.allocPrint(aa, "{s} {s}", .{ syms.items[j], syms.items[j + 1] });
                if (self.merges.get(pair)) |rank| {
                    if (rank < best_rank) {
                        best_rank = rank;
                        best_idx = j;
                    }
                }
            }

            const idx = best_idx orelse break;
            const merged = try std.fmt.allocPrint(aa, "{s}{s}", .{ syms.items[idx], syms.items[idx + 1] });
            syms.items[idx] = merged;
            _ = syms.orderedRemove(idx + 1);
        }

        for (syms.items) |s| {
            if (self.vocab.get(s)) |id| {
                try out.append(id);
            }
        }
    }

    pub fn decodeToWriter(self: *const BpeTokenizer, tok_id: u32, writer: anytype) !void {
        if (tok_id >= self.tokens.len) return;
        const tok = self.tokens[tok_id];
        var view = std.unicode.Utf8View.initUnchecked(tok);
        var it = view.iterator();
        while (it.nextCodepoint()) |cp| {
            if (gpt2CodepointToByte(cp)) |b| {
                try writer.writeByte(b);
            }
        }
    }
};

fn gpt2CodepointToByte(cp: u21) ?u8 {
    if ((cp >= 33 and cp <= 126) or (cp >= 161 and cp <= 172) or (cp >= 174 and cp <= 255)) {
        return @intCast(cp);
    }
    if (cp < 256) return null;
    var next_cp: u21 = 256;
    for (0..256) |b| {
        const is_direct = (b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174 and b <= 255);
        if (!is_direct) {
            if (next_cp == cp) return @intCast(b);
            next_cp += 1;
        }
    }
    return null;
}
