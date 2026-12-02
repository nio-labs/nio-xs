const std = @import("std");
const gguf = @import("gguf.zig");
const quant = @import("quant.zig");
const bpe = @import("bpe.zig");
const lora = @import("lora.zig");

const LayerWeights = struct {
    attn_norm: [*]const u8,
    attn_norm_dtype: u32,
    wq: [*]const u8,
    wq_dtype: u32,
    wk: [*]const u8,
    wk_dtype: u32,
    wv: [*]const u8,
    wv_dtype: u32,
    wo: [*]const u8,
    wo_dtype: u32,
    ffn_norm: [*]const u8,
    ffn_norm_dtype: u32,
    w_gate: [*]const u8,
    w_gate_dtype: u32,
    w_up: [*]const u8,
    w_up_dtype: u32,
    w_down: [*]const u8,
    w_down_dtype: u32,
};

fn rmsNorm(out: []f32, x: []const f32, weight_ptr: [*]const u8, eps: f32) void {
    const w: [*]const f32 = @ptrCast(@alignCast(weight_ptr));
    const ss = quant.dotF32(x, x) / @as(f32, @floatFromInt(x.len));
    const inv = 1.0 / @sqrt(ss + eps);
    for (0..x.len) |i| {
        out[i] = x[i] * inv * w[i];
    }
}

fn applyRope(vec: []f32, n_heads: usize, head_dim: usize, pos: usize, freq_base: f32) void {
    const half = head_dim / 2;
    const pos_f: f32 = @floatFromInt(pos);
    const hd_f: f32 = @floatFromInt(head_dim);
    for (0..half) |i| {
        const exp_val = -(@as(f32, @floatFromInt(2 * i)) / hd_f);
        const freq = std.math.pow(f32, freq_base, exp_val);
        const angle = pos_f * freq;
        const c = @cos(angle);
        const s = @sin(angle);
        for (0..n_heads) |h| {
            const base = h * head_dim;
            const x0 = vec[base + 2 * i];
            const x1 = vec[base + 2 * i + 1];
            vec[base + 2 * i] = x0 * c - x1 * s;
            vec[base + 2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

fn softmax(x: []f32) void {
    var max_v: f32 = x[0];
    for (x[1..]) |v| {
        if (v > max_v) max_v = v;
    }
    var sum: f32 = 0.0;
    for (x) |*v| {
        v.* = @exp(v.* - max_v);
        sum += v.*;
    }
    const inv = 1.0 / sum;
    for (x) |*v| {
        v.* *= inv;
    }
}

fn sampleToken(logits: []f32, temp: f32, rng: std.Random) u32 {
    if (temp <= 0.05) {
        var best_i: usize = 0;
        var best_v: f32 = logits[0];
        for (logits[1..], 1..) |v, i| {
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
        return @intCast(best_i);
    }

    // Top-k=40 + temp sampling
    var top_idx = [_]usize{0} ** 40;
    var top_val = [_]f32{-std.math.inf(f32)} ** 40;
    for (logits, 0..) |v, i| {
        if (v > top_val[39]) {
            var pos: usize = 39;
            while (pos > 0 and top_val[pos - 1] < v) : (pos -= 1) {
                top_val[pos] = top_val[pos - 1];
                top_idx[pos] = top_idx[pos - 1];
            }
            top_val[pos] = v;
            top_idx[pos] = i;
        }
    }

    const max_v = top_val[0];
    var probs = [_]f32{0.0} ** 40;
    var sum: f32 = 0.0;
    for (0..40) |k| {
        const p = @exp((top_val[k] - max_v) / temp);
        probs[k] = p;
        sum += p;
    }
    // Top-p = 0.90 nucleus truncation (matches nioxs AstEngine)
    const target_mass = sum * 0.90;
    var kept_mass: f32 = 0.0;
    var cutoff: usize = 0;
    while (cutoff < 40) : (cutoff += 1) {
        kept_mass += probs[cutoff];
        if (kept_mass >= target_mass) {
            cutoff += 1;
            break;
        }
    }
    if (cutoff == 0) cutoff = 1;
    var r = rng.float(f32) * kept_mass;
    for (0..cutoff) |k| {
        r -= probs[k];
        if (r <= 0.0) return @intCast(top_idx[k]);
    }
    return @intCast(top_idx[0]);
}

fn printUsage() void {
    std.debug.print(
        \\Usage: nioxxs <orca-xxs|orca-xs|owl|owl-xs|mink|mink-xs> [options] <prompt>
        \\       nioxxs -m <model.gguf> [options] <prompt>
        \\Models:
        \\  orca-xxs            Orca XXS 15L Q4_K_M 6-pod fleet (Lead -> Reasoner/Action; --pod <name> for direct pod)
        \\  orca-xs             Orca XS 135M 13-pod fleet (Lead -> Pod/Reasoner; --pod <name>, --verify)
        \\  owl | owl-xs        Owl XS 135M Q4_K_M + Folio LoRA (--folio <kids|encyclopedia|finance|analyst|novel|romance>)
        \\  mink | mink-xs      Mink XS 135M + Wave 1 LoRA (--scout, --lora <rust-cargo|python-async|...>)
        \\Options:
        \\  -m, --model <path>  Explicit path to GGUF model
        \\  --pod <name>        Explicit pod name (orca-xxs / orca-xs)
        \\  --lora <domain>     Wave 1 LoRA domain for mink / mink-xs
        \\  --folio <name>      Folio LoRA for owl / owl-xs (default: encyclopedia)
        \\  --update, -u        Re-download latest models/LoRAs from GitHub Releases
        \\  --web               Enable lightweight DuckDuckGo Web Scout snippet grounding
        \\  -n, --max-tokens N  Max tokens to generate (default: 512)
        \\  --temp <f>          Sampling temperature (default: 0.1 for orca-xxs, 0.35 otherwise)
        \\
    , .{});
}

fn fileExists(path: []const u8) bool {
    std.fs.cwd().access(path, .{}) catch return false;
    return true;
}

const KNOWN_XXS_PODS = [_][]const u8{
    "lead",
    "reasoner",
    "explain-docs",
    "writing-edit",
    "ops-cli",
    "general",
};

const KNOWN_XS_PODS = [_][]const u8{
    "pod-0",
    "pod-1",
    "pod-2",
    "pod-3",
    "pod-4",
    "pod-5",
    "reasoner",
    "architect",
    "algo-reasoner",
    "repair-reasoner",
    "test-reasoner",
    "security-reasoner",
};

const MINK_WAVE1_LORAS = [_][]const u8{
    "rust-cargo",
    "python-async",
    "typescript-node",
    "cpp-c",
    "java-kotlin",
    "csharp-dotnet",
    "bash-linux",
    "swift-ios",
    "php-laravel",
};

const OWL_FOLIOS = [_][]const u8{
    "kids",
    "encyclopedia",
    "finance",
    "analyst",
    "novel",
    "romance",
};

fn extractRoutePod(text: []const u8) ?[]const u8 {
    const start_tag = "<route>";
    const end_tag = "</route>";
    if (std.mem.indexOf(u8, text, start_tag)) |s_idx| {
        const after = text[s_idx + start_tag.len ..];
        if (std.mem.indexOf(u8, after, end_tag)) |e_idx| {
            const pod = std.mem.trim(u8, after[0..e_idx], " \t\r\n");
            if (pod.len > 0 and pod.len <= 64) return pod;
        }
    }
    const trimmed = std.mem.trim(u8, text, " \t\r\n.,:;");
    for (KNOWN_XXS_PODS) |known| {
        if (std.mem.eql(u8, trimmed, known)) return known;
    }
    for (KNOWN_XS_PODS) |known| {
        if (std.mem.indexOf(u8, trimmed, known) != null) return known;
    }
    return null;
}

fn systemPromptForModel(model_path: []const u8) []const u8 {
    if (std.mem.indexOf(u8, model_path, "orca-xxs-lead") != null) {
        return "You are Orca XXS Lead. Reply with ONLY the single best pod id from: reasoner (planning, pros/cons, multi-step analysis or troubleshooting checklists), explain-docs (plain-English technical/concept explanations or text summaries), writing-edit (grammar fixes, email/message drafting, rewriting or tone editing), ops-cli (shell, Linux, Git, Docker, or CLI commands), general (everyday concise Q&A, definitions, or daily assistant tasks).";
    }
    if (std.mem.indexOf(u8, model_path, "explain-docs") != null) {
        return "You are Orca XXS Explain Docs. Explain concepts clearly in plain English or summarize text into crisp bullets.";
    }
    if (std.mem.indexOf(u8, model_path, "writing-edit") != null) {
        return "You are Orca XXS Writing Edit. Fix grammar, rewrite clearly, or draft concise, natural emails and messages.";
    }
    if (std.mem.indexOf(u8, model_path, "ops-cli") != null) {
        return "You are Orca XXS Ops CLI. Provide exact, safe shell, Linux, Git, or container commands and concise steps.";
    }
    if (std.mem.indexOf(u8, model_path, "general") != null) {
        return "You are Orca XXS General. Answer everyday questions clearly, accurately, and concisely.";
    }
    if (std.mem.indexOf(u8, model_path, "orca-xs-lead") != null) {
        return "You are Orca XS Lead (135M). Reply with ONLY the single best pod id from: pod-0 (general coding and algorithms), pod-1 (systems, concurrency, and low-level implementation), pod-2 (web, APIs, and structured JSON/data), pod-3 (queries, transforms, and regex/parsing), pod-4 (shell, Linux, Git, Docker, and CLI operations), pod-5 (plain-English docs, summaries, and general Q&A), reasoner (step-by-step <think> analysis and planning), architect (system design, component breakdown, and infra debugging), algo-reasoner (base cases, invariants, complexity, and math/logic verification), repair-reasoner (error-guided bug diagnosis and fixing broken code), test-reasoner (boundary cases and unit test generation), security-reasoner (hazard auditing and hardened fixes).";
    }
    if (std.mem.indexOf(u8, model_path, "orca-xs-pod-0") != null) return "You are Orca XS Pod-0. Write clean, accurate, zero-filler general code and algorithms.";
    if (std.mem.indexOf(u8, model_path, "orca-xs-pod-1") != null) return "You are Orca XS Pod-1. Write safe, efficient systems, concurrency, and low-level code.";
    if (std.mem.indexOf(u8, model_path, "orca-xs-pod-2") != null) return "You are Orca XS Pod-2. Write clean web, API, and structured JSON/data code.";
    if (std.mem.indexOf(u8, model_path, "orca-xs-pod-3") != null) return "You are Orca XS Pod-3. Write accurate queries, data transforms, and regex/parsing solutions.";
    if (std.mem.indexOf(u8, model_path, "orca-xs-pod-4") != null) return "You are Orca XS Pod-4. Provide exact, safe shell, Linux, Git, Docker, and CLI commands.";
    if (std.mem.indexOf(u8, model_path, "orca-xs-pod-5") != null) return "You are Orca XS Pod-5. Explain concepts clearly in plain English, crisp bullets, or concise Q&A.";
    if (std.mem.indexOf(u8, model_path, "orca-xs-architect") != null) return "You are Orca XS Architect. Analyze system design and root causes in <think>...</think>, then give ordered steps.";
    if (std.mem.indexOf(u8, model_path, "orca-xs-algo-reasoner") != null) return "You are Orca XS Algo Reasoner. Verify base cases, complexity, and edge cases in <think>...</think>, then output the solution.";
    if (std.mem.indexOf(u8, model_path, "orca-xs-repair-reasoner") != null) return "You are Orca XS Repair Reasoner. Fix the buggy code cleanly. Output ONLY the fixed code inside a fenced code block.";
    if (std.mem.indexOf(u8, model_path, "orca-xs-test-reasoner") != null) return "You are Orca XS Test Reasoner. Reason about boundary cases in <think>...</think>, then write concise unit tests.";
    if (std.mem.indexOf(u8, model_path, "orca-xs-security-reasoner") != null) return "You are Orca XS Security Reasoner. Audit hazards in <think>...</think>, then output a hardened fix.";
    if (std.mem.indexOf(u8, model_path, "orca-xs-reasoner") != null) return "You are Orca XS Reasoner. Think step-by-step in concise <think>...</think> bullets, then give the final answer.";
    if (std.mem.indexOf(u8, model_path, "mink-xs") != null) return "You are Nio Mink XS (135M), created by Nio Labs. Give one direct, concise answer or one clean code block, then stop.";
    if (std.mem.indexOf(u8, model_path, "reasoner") != null) {
        return "You are Orca XXS Reasoner. Break down the task into a clear, concise 3-5 bullet plan or checklist.";
    }
    return "You are Orca XXS, a concise, helpful assistant developed by Nio Labs.";
}

fn runInference(
    allocator: std.mem.Allocator,
    model_path: []const u8,
    user_prompt: []const u8,
    max_tokens: usize,
    temp: f32,
    repeat_penalty: f32,
    capture_only: bool,
    lora_dir: ?[]const u8,
) !?[]u8 {
    var gf = try gguf.GgufFile.open(allocator, model_path);
    defer gf.deinit();
    const cfg = gf.cfg;

    var maybe_lora: ?lora.LoraAdapter = if (lora_dir) |ldir|
        lora.LoraAdapter.load(allocator, ldir, cfg.n_layers) catch null
    else
        null;
    defer if (maybe_lora) |*la| la.deinit();
    const lora_tmp = try allocator.alloc(f32, if (maybe_lora) |la| la.max_r else 1);
    defer allocator.free(lora_tmp);

    var tok = try bpe.BpeTokenizer.init(allocator, gf.tokens, gf.token_types, gf.merges);
    defer tok.deinit();

    const sys_prompt = systemPromptForModel(model_path);
    const formatted = try std.fmt.allocPrint(
        allocator,
        "<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n",
        .{ sys_prompt, user_prompt },
    );
    defer allocator.free(formatted);

    var prompt_ids = std.ArrayList(u32).init(allocator);
    defer prompt_ids.deinit();
    try tok.encode(formatted, &prompt_ids);

    const max_ctx: usize = @min(cfg.context_length, 1024);
    const kv_dim = cfg.n_kv_heads * cfg.head_dim;

    var layers = try allocator.alloc(LayerWeights, cfg.n_layers);
    defer allocator.free(layers);

    var name_buf: [64]u8 = undefined;
    for (0..cfg.n_layers) |l| {
        const an = try gf.tensorBytes(try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_norm.weight", .{l}));
        const wq = try gf.tensorBytes(try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_q.weight", .{l}));
        const wk = try gf.tensorBytes(try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_k.weight", .{l}));
        const wv = try gf.tensorBytes(try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_v.weight", .{l}));
        const wo = try gf.tensorBytes(try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_output.weight", .{l}));
        const fn_ = try gf.tensorBytes(try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_norm.weight", .{l}));
        const wg = try gf.tensorBytes(try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_gate.weight", .{l}));
        const wu = try gf.tensorBytes(try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_up.weight", .{l}));
        const wd = try gf.tensorBytes(try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_down.weight", .{l}));
        layers[l] = .{
            .attn_norm = an.ptr,
            .attn_norm_dtype = an.info.dtype,
            .wq = wq.ptr,
            .wq_dtype = wq.info.dtype,
            .wk = wk.ptr,
            .wk_dtype = wk.info.dtype,
            .wv = wv.ptr,
            .wv_dtype = wv.info.dtype,
            .wo = wo.ptr,
            .wo_dtype = wo.info.dtype,
            .ffn_norm = fn_.ptr,
            .ffn_norm_dtype = fn_.info.dtype,
            .w_gate = wg.ptr,
            .w_gate_dtype = wg.info.dtype,
            .w_up = wu.ptr,
            .w_up_dtype = wu.info.dtype,
            .w_down = wd.ptr,
            .w_down_dtype = wd.info.dtype,
        };
    }

    const embd = try gf.tensorBytes("token_embd.weight");
    const embd_row_bytes = try quant.rowByteSize(embd.info.dtype, cfg.dim);
    const out_norm = try gf.tensorBytes("output_norm.weight");

    // Compact f16 KV cache (~9 MB for 1024 ctx)
    const k_cache = try allocator.alloc(f16, cfg.n_layers * max_ctx * kv_dim);
    defer allocator.free(k_cache);
    const v_cache = try allocator.alloc(f16, cfg.n_layers * max_ctx * kv_dim);
    defer allocator.free(v_cache);

    const x = try allocator.alloc(f32, cfg.dim);
    defer allocator.free(x);
    const xb = try allocator.alloc(f32, cfg.dim);
    defer allocator.free(xb);
    const xb2 = try allocator.alloc(f32, cfg.dim);
    defer allocator.free(xb2);
    const q = try allocator.alloc(f32, cfg.n_heads * cfg.head_dim);
    defer allocator.free(q);
    const k = try allocator.alloc(f32, kv_dim);
    defer allocator.free(k);
    const v = try allocator.alloc(f32, kv_dim);
    defer allocator.free(v);
    const att = try allocator.alloc(f32, max_ctx);
    defer allocator.free(att);
    const hb = try allocator.alloc(f32, cfg.hidden_dim);
    defer allocator.free(hb);
    const hb2 = try allocator.alloc(f32, cfg.hidden_dim);
    defer allocator.free(hb2);
    const logits = try allocator.alloc(f32, cfg.vocab_size);
    defer allocator.free(logits);

    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    var pool = try quant.MatmulPool.init(allocator);
    defer pool.deinit();
    const stdout = std.io.getStdOut().writer();
    const heads_per_kv = cfg.n_heads / cfg.n_kv_heads;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));

    var history = std.ArrayList(u32).init(allocator);
    defer history.deinit();

    var captured = std.ArrayList(u8).init(allocator);
    errdefer captured.deinit();

    var fence_count: usize = 0;
    var backtick_run: usize = 0;
    var last_char: u8 = '\n';

    var token: u32 = prompt_ids.items[0];
    var pos: usize = 0;
    const total_steps = @min(max_ctx, prompt_ids.items.len + max_tokens);

    while (pos < total_steps) : (pos += 1) {
        const tok_off = @as(usize, token) * embd_row_bytes;
        try quant.dequantizeRow(embd.info.dtype, embd.ptr + tok_off, x);

        for (0..cfg.n_layers) |l| {
            const lw = layers[l];
            rmsNorm(xb, x, lw.attn_norm, cfg.rms_eps);

            try pool.matmul(lw.wq_dtype, lw.wq, cfg.n_heads * cfg.head_dim, cfg.dim, xb, q);
            try pool.matmul(lw.wk_dtype, lw.wk, kv_dim, cfg.dim, xb, k);
            try pool.matmul(lw.wv_dtype, lw.wv, kv_dim, cfg.dim, xb, v);
            if (maybe_lora) |la| {
                const ll = la.layers[l];
                if (ll.q) |*p| p.apply(xb, q, lora_tmp);
                if (ll.k) |*p| p.apply(xb, k, lora_tmp);
                if (ll.v) |*p| p.apply(xb, v, lora_tmp);
            }

            applyRope(q, cfg.n_heads, cfg.head_dim, pos, cfg.rope_freq_base);
            applyRope(k, cfg.n_kv_heads, cfg.head_dim, pos, cfg.rope_freq_base);

            const kv_off = (l * max_ctx + pos) * kv_dim;
            for (0..kv_dim) |j| {
                k_cache[kv_off + j] = @floatCast(k[j]);
                v_cache[kv_off + j] = @floatCast(v[j]);
            }

            // Attention
            @memset(xb, 0.0);
            for (0..cfg.n_heads) |h| {
                const kvh = h / heads_per_kv;
                const qh = q[h * cfg.head_dim ..][0..cfg.head_dim];
                for (0..pos + 1) |t| {
                    const kt_off = (l * max_ctx + t) * kv_dim + kvh * cfg.head_dim;
                    var dot: f32 = 0.0;
                    for (0..cfg.head_dim) |d| {
                        dot += qh[d] * @as(f32, @floatCast(k_cache[kt_off + d]));
                    }
                    att[t] = dot * scale;
                }
                softmax(att[0 .. pos + 1]);

                const out_h = xb[h * cfg.head_dim ..][0..cfg.head_dim];
                for (0..pos + 1) |t| {
                    const a = att[t];
                    const vt_off = (l * max_ctx + t) * kv_dim + kvh * cfg.head_dim;
                    for (0..cfg.head_dim) |d| {
                        out_h[d] += a * @as(f32, @floatCast(v_cache[vt_off + d]));
                    }
                }
            }

            try pool.matmul(lw.wo_dtype, lw.wo, cfg.dim, cfg.n_heads * cfg.head_dim, xb, xb2);
            if (maybe_lora) |la| {
                if (la.layers[l].o) |*p| p.apply(xb, xb2, lora_tmp);
            }
            for (0..cfg.dim) |j| x[j] += xb2[j];

            // FFN (SwiGLU)
            rmsNorm(xb, x, lw.ffn_norm, cfg.rms_eps);
            try pool.matmul(lw.w_gate_dtype, lw.w_gate, cfg.hidden_dim, cfg.dim, xb, hb);
            try pool.matmul(lw.w_up_dtype, lw.w_up, cfg.hidden_dim, cfg.dim, xb, hb2);
            if (maybe_lora) |la| {
                const ll = la.layers[l];
                if (ll.gate) |*p| p.apply(xb, hb, lora_tmp);
                if (ll.up) |*p| p.apply(xb, hb2, lora_tmp);
            }
            for (0..cfg.hidden_dim) |j| {
                const val = hb[j];
                const sig = 1.0 / (1.0 + @exp(-val));
                hb[j] = (val * sig) * hb2[j];
            }
            try pool.matmul(lw.w_down_dtype, lw.w_down, cfg.dim, cfg.hidden_dim, hb, xb);
            if (maybe_lora) |la| {
                if (la.layers[l].down) |*p| p.apply(hb, xb, lora_tmp);
            }
            for (0..cfg.dim) |j| x[j] += xb[j];
        }

        if (pos + 1 < prompt_ids.items.len) {
            token = prompt_ids.items[pos + 1];
            continue;
        }

        rmsNorm(xb, x, out_norm.ptr, cfg.rms_eps);
        try pool.matmul(embd.info.dtype, embd.ptr, cfg.vocab_size, cfg.dim, xb, logits);

        // Apply repetition penalty over recent generated tokens
        if (repeat_penalty > 1.0) {
            const h_start = if (history.items.len > 64) history.items.len - 64 else 0;
            for (history.items[h_start..]) |prev_tok| {
                if (prev_tok < logits.len) {
                    if (logits[prev_tok] > 0.0) {
                        logits[prev_tok] /= repeat_penalty;
                    } else {
                        logits[prev_tok] *= repeat_penalty;
                    }
                }
            }
        }

        const next_tok = sampleToken(logits, temp, rng);
        if (next_tok == cfg.eos_id) break;
        if (next_tok < tok.tokens.len) {
            const s = tok.tokens[next_tok];
            if (std.mem.eql(u8, s, "<|im_end|>") or std.mem.eql(u8, s, "<|endoftext|>")) break;
        }
        try history.append(next_tok);
        var tok_buf = std.ArrayList(u8).init(allocator);
        defer tok_buf.deinit();
        try tok.decodeToWriter(next_tok, tok_buf.writer());
        for (tok_buf.items) |ch| {
            if (ch == '`') {
                backtick_run += 1;
                if (backtick_run == 3) {
                    fence_count += 1;
                    backtick_run = 0;
                }
            } else {
                backtick_run = 0;
            }
            last_char = ch;
        }
        if (capture_only) {
            try captured.appendSlice(tok_buf.items);
        } else {
            try stdout.writeAll(tok_buf.items);
        }
        if (!capture_only and fence_count >= 2 and std.mem.indexOf(u8, model_path, "mink-xs") != null) {
            break;
        }
        token = next_tok;
    }

    if (capture_only) {
        return try captured.toOwnedSlice();
    }
    captured.deinit();
    if (fence_count % 2 == 1) {
        if (last_char != '\n') try stdout.writeByte('\n');
        try stdout.writeAll("```\n");
    } else {
        try stdout.writeByte('\n');
    }
    return null;
}

fn getModelsDir(allocator: std.mem.Allocator) ![]u8 {
    const home = std.process.getEnvVarOwned(allocator, "HOME") catch
        (std.process.getEnvVarOwned(allocator, "USERPROFILE") catch
            try allocator.dupe(u8, "."));
    defer allocator.free(home);
    const models_dir = try std.fs.path.join(allocator, &.{ home, ".nioxs", "models" });
    std.fs.cwd().makePath(models_dir) catch {};
    return models_dir;
}

fn downloadFileCurl(allocator: std.mem.Allocator, url: []const u8, dest_path: []const u8) bool {
    const tmp_path = std.fmt.allocPrint(allocator, "{s}.part", .{dest_path}) catch return false;
    defer allocator.free(tmp_path);
    const curl_bin = if (@import("builtin").os.tag == .windows) "curl.exe" else "curl";
    var child = std.process.Child.init(&.{ curl_bin, "-fsSL", "-o", tmp_path, url }, allocator);
    child.stdout_behavior = .Ignore;
    child.stderr_behavior = .Ignore;
    const term = child.spawnAndWait() catch return false;
    switch (term) {
        .Exited => |code| {
            if (code == 0) {
                std.fs.cwd().rename(tmp_path, dest_path) catch return false;
                return true;
            }
        },
        else => {},
    }
    std.fs.cwd().deleteFile(tmp_path) catch {};
    return false;
}

fn fetchWebGrounding(allocator: std.mem.Allocator, query: []const u8) ?[]u8 {
    const curl_bin = if (@import("builtin").os.tag == .windows) "curl.exe" else "curl";
    const q_arg = std.fmt.allocPrint(allocator, "q={s}", .{query}) catch return null;
    defer allocator.free(q_arg);

    var child = std.process.Child.init(
        &.{
            curl_bin,
            "-fsSL",
            "--max-time",
            "6",
            "-G",
            "--data-urlencode",
            q_arg,
            "--data",
            "format=json&no_html=1&skip_disambig=1",
            "https://api.duckduckgo.com/",
        },
        allocator,
    );
    child.stdout_behavior = .Pipe;
    child.stderr_behavior = .Ignore;
    child.spawn() catch return null;
    const body = child.stdout.?.readToEndAlloc(allocator, 32768) catch return null;
    defer allocator.free(body);
    const term = child.wait() catch return null;
    switch (term) {
        .Exited => |code| if (code != 0) return null,
        else => return null,
    }

    const parsed = std.json.parseFromSlice(std.json.Value, allocator, body, .{ .ignore_unknown_fields = true }) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;

    var raw_snip: ?[]const u8 = null;
    if (parsed.value.object.get("AbstractText")) |abs| {
        if (abs == .string and abs.string.len > 0) raw_snip = abs.string;
    }
    if (raw_snip == null) {
        if (parsed.value.object.get("RelatedTopics")) |topics| {
            if (topics == .array and topics.array.items.len > 0) {
                const first = topics.array.items[0];
                if (first == .object) {
                    if (first.object.get("Text")) |txt| {
                        if (txt == .string and txt.string.len > 0) raw_snip = txt.string;
                    }
                }
            }
        }
    }
    const snip = raw_snip orelse return null;
    const trimmed = std.mem.trim(u8, snip, " \t\r\n");
    if (trimmed.len == 0) return null;

    const max_len: usize = 240;
    const cut = if (trimmed.len > max_len) trimmed[0..max_len] else trimmed;
    return allocator.dupe(u8, cut) catch null;
}

var force_update_models: bool = false;

fn ensureModelFile(allocator: std.mem.Allocator, models_dir: []const u8, filename: []const u8) ![]u8 {
    const dest_path = try std.fs.path.join(allocator, &.{ models_dir, filename });
    if (!force_update_models and fileExists(dest_path)) return dest_path;

    std.debug.print("[nioxxs] {s} {s}...\n", .{ if (force_update_models) "updating" else "auto-pulling", filename });
    const tags: []const []const u8 = if (std.mem.startsWith(u8, filename, "orca-xxs-"))
        &.{ "v0.9.1", "v0.9.0" }
    else
        &.{ "v0.9.2", "v0.9.1", "v0.8.0", "v0.7.0", "v0.6.0" };

    for (tags) |tag| {
        const url = try std.fmt.allocPrint(
            allocator,
            "https://github.com/nio-labs/nio-xs-models/releases/download/{s}/{s}",
            .{ tag, filename },
        );
        defer allocator.free(url);
        if (downloadFileCurl(allocator, url, dest_path)) {
            return dest_path;
        }
    }
    return dest_path;
}

fn ensureLoraDir(
    allocator: std.mem.Allocator,
    models_dir: []const u8,
    subdir: []const u8,
    tag: []const u8,
    folder: []const u8,
) !?[]u8 {
    const dest_parent = try std.fs.path.join(allocator, &.{ models_dir, subdir });
    defer allocator.free(dest_parent);
    try std.fs.cwd().makePath(dest_parent);

    const dest_dir = try std.fs.path.join(allocator, &.{ dest_parent, folder });
    const adapter_path = try std.fs.path.join(allocator, &.{ dest_dir, "adapter_model.safetensors" });
    defer allocator.free(adapter_path);
    if (!force_update_models and fileExists(adapter_path)) return dest_dir;

    const archive_name = try std.fmt.allocPrint(allocator, "{s}.tar.gz", .{folder});
    defer allocator.free(archive_name);
    const tmp_tar = try std.fs.path.join(allocator, &.{ dest_parent, archive_name });
    defer allocator.free(tmp_tar);

    const url = try std.fmt.allocPrint(
        allocator,
        "https://github.com/nio-labs/nio-xs-models/releases/download/{s}/{s}",
        .{ tag, archive_name },
    );
    defer allocator.free(url);

    std.debug.print("[nioxxs] auto-pulling LoRA {s} ({s})...\n", .{ archive_name, tag });
    if (!downloadFileCurl(allocator, url, tmp_tar)) {
        allocator.free(dest_dir);
        return null;
    }

    var child = std.process.Child.init(&.{ "tar", "-xzf", tmp_tar, "-C", dest_parent }, allocator);
    child.stdout_behavior = .Ignore;
    child.stderr_behavior = .Ignore;
    _ = child.spawnAndWait() catch {
        std.fs.cwd().deleteFile(tmp_tar) catch {};
        allocator.free(dest_dir);
        return null;
    };
    std.fs.cwd().deleteFile(tmp_tar) catch {};
    if (fileExists(adapter_path)) return dest_dir;
    allocator.free(dest_dir);
    return null;
}

fn checkModelUpgradePrompt(allocator: std.mem.Allocator, models_dir: []const u8) void {
    if (force_update_models or !std.posix.isatty(std.io.getStdIn().handle)) return;

    const stamp_path = std.fs.path.join(allocator, &.{ models_dir, ".latest_release" }) catch return;
    defer allocator.free(stamp_path);

    const installed: []u8 = std.fs.cwd().readFileAlloc(allocator, stamp_path, 128) catch
        (allocator.dupe(u8, "") catch return);
    defer allocator.free(installed);
    const installed_trim = std.mem.trim(u8, installed, " \t\r\n");

    var child = std.process.Child.init(
        &.{ "curl", "-fsSL", "--max-time", "2", "https://api.github.com/repos/nio-labs/nio-xs-models/releases/latest" },
        allocator,
    );
    child.stdout_behavior = .Pipe;
    child.stderr_behavior = .Ignore;
    child.spawn() catch return;
    const body = child.stdout.?.readToEndAlloc(allocator, 256 * 1024) catch {
        _ = child.wait() catch {};
        return;
    };
    defer allocator.free(body);
    _ = child.wait() catch {};

    const key = "\"tag_name\":\"";
    const k_idx = std.mem.indexOf(u8, body, key) orelse return;
    const after = body[k_idx + key.len ..];
    const q_idx = std.mem.indexOfScalar(u8, after, '"') orelse return;
    const latest_tag = after[0..q_idx];
    if (latest_tag.len == 0 or std.mem.eql(u8, installed_trim, latest_tag)) return;

    if (installed_trim.len == 0) {
        std.fs.cwd().writeFile(.{ .sub_path = stamp_path, .data = latest_tag }) catch {};
        return;
    }

    std.debug.print("[nioxxs] Model update available: {s} (installed: {s}). Upgrade? [y/N]: ", .{ latest_tag, installed_trim });
    var buf: [16]u8 = undefined;
    const line = std.io.getStdIn().reader().readUntilDelimiterOrEof(&buf, '\n') catch null;
    if (line) |ans| {
        const t = std.mem.trim(u8, ans, " \t\r\n");
        if (t.len > 0 and (t[0] == 'y' or t[0] == 'Y')) {
            force_update_models = true;
            std.fs.cwd().writeFile(.{ .sub_path = stamp_path, .data = latest_tag }) catch {};
        }
    }
}

fn containsCaseInsensitive(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or haystack.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn detectMinkLora(prompt: []const u8) ?[]const u8 {
    if (containsCaseInsensitive(prompt, "rust") or containsCaseInsensitive(prompt, "cargo")) return "rust-cargo";
    if (containsCaseInsensitive(prompt, "asyncio") or containsCaseInsensitive(prompt, "aiohttp") or containsCaseInsensitive(prompt, "async def") or containsCaseInsensitive(prompt, "fastapi")) return "python-async";
    if (containsCaseInsensitive(prompt, "typescript") or containsCaseInsensitive(prompt, "node") or containsCaseInsensitive(prompt, "javascript")) return "typescript-node";
    if (containsCaseInsensitive(prompt, "c++") or containsCaseInsensitive(prompt, "cpp")) return "cpp-c";
    if (containsCaseInsensitive(prompt, "java") or containsCaseInsensitive(prompt, "kotlin")) return "java-kotlin";
    if (containsCaseInsensitive(prompt, "c#") or containsCaseInsensitive(prompt, "csharp") or containsCaseInsensitive(prompt, "dotnet")) return "csharp-dotnet";
    if (containsCaseInsensitive(prompt, "bash") or containsCaseInsensitive(prompt, "linux") or containsCaseInsensitive(prompt, "shell")) return "bash-linux";
    if (containsCaseInsensitive(prompt, "swift") or containsCaseInsensitive(prompt, "ios")) return "swift-ios";
    if (containsCaseInsensitive(prompt, "php") or containsCaseInsensitive(prompt, "laravel")) return "php-laravel";
    return null;
}

fn detectOwlFolio(prompt: []const u8) []const u8 {
    if (containsCaseInsensitive(prompt, "kid") or containsCaseInsensitive(prompt, "child") or containsCaseInsensitive(prompt, "story")) return "kids";
    if (containsCaseInsensitive(prompt, "finance") or containsCaseInsensitive(prompt, "stock") or containsCaseInsensitive(prompt, "revenue") or containsCaseInsensitive(prompt, "budget")) return "finance";
    if (containsCaseInsensitive(prompt, "analyze") or containsCaseInsensitive(prompt, "analyst") or containsCaseInsensitive(prompt, "compare") or containsCaseInsensitive(prompt, "report")) return "analyst";
    if (containsCaseInsensitive(prompt, "novel") or containsCaseInsensitive(prompt, "chapter") or containsCaseInsensitive(prompt, "fiction")) return "novel";
    if (containsCaseInsensitive(prompt, "romance") or containsCaseInsensitive(prompt, "love")) return "romance";
    return "encyclopedia";
}

fn resolveXxsPodPath(allocator: std.mem.Allocator, models_dir: []const u8, pod: []const u8) ![]u8 {
    const q4_name = try std.fmt.allocPrint(allocator, "orca-xxs-{s}-80m-q4_k_m.gguf", .{pod});
    defer allocator.free(q4_name);
    const q4_path = try ensureModelFile(allocator, models_dir, q4_name);
    if (fileExists(q4_path)) return q4_path;
    allocator.free(q4_path);

    const q8_name = try std.fmt.allocPrint(allocator, "orca-xxs-{s}-70m-q8_0.gguf", .{pod});
    defer allocator.free(q8_name);
    return try ensureModelFile(allocator, models_dir, q8_name);
}

fn extractPythonCode(text: []const u8) ?[]const u8 {
    if (std.mem.indexOf(u8, text, "```python")) |start| {
        const after = text[start + 9 ..];
        const body_start = if (std.mem.indexOfScalar(u8, after, '\n')) |nl| after[nl + 1 ..] else after;
        if (std.mem.indexOf(u8, body_start, "```")) |end| {
            const trimmed = std.mem.trim(u8, body_start[0..end], " \t\r\n");
            if (trimmed.len > 0) return trimmed;
        }
    }
    if (std.mem.indexOf(u8, text, "```")) |start| {
        const after = text[start + 3 ..];
        const body_start = if (std.mem.indexOfScalar(u8, after, '\n')) |nl| after[nl + 1 ..] else after;
        if (std.mem.indexOf(u8, body_start, "```")) |end| {
            const trimmed = std.mem.trim(u8, body_start[0..end], " \t\r\n");
            if (trimmed.len > 0) return trimmed;
        }
    }
    if (std.mem.indexOf(u8, text, "def ") != null) {
        return std.mem.trim(u8, text, " \t\r\n");
    }
    return null;
}

fn verifyPythonCode(allocator: std.mem.Allocator, code: []const u8) !?[]u8 {
    const py_bin = if (@import("builtin").os.tag == .windows) "python" else "python3";
    var child = std.process.Child.init(&.{ py_bin, "-c", code }, allocator);
    child.stdout_behavior = .Ignore;
    child.stderr_behavior = .Pipe;
    try child.spawn();
    const stderr_bytes = try child.stderr.?.readToEndAlloc(allocator, 8192);
    errdefer allocator.free(stderr_bytes);
    const term = try child.wait();
    switch (term) {
        .Exited => |code_exit| {
            if (code_exit == 0) {
                allocator.free(stderr_bytes);
                return null;
            }
        },
        else => {},
    }
    const trimmed = std.mem.trim(u8, stderr_bytes, " \t\r\n");
    if (trimmed.len == 0) {
        allocator.free(stderr_bytes);
        return try allocator.dupe(u8, "python verification failed");
    }
    const duped = try allocator.dupe(u8, trimmed);
    allocator.free(stderr_bytes);
    return duped;
}

fn runWithVerify(
    allocator: std.mem.Allocator,
    models_dir: []const u8,
    pod_path: []const u8,
    repair_override: ?[]const u8,
    user_prompt: []const u8,
    max_tokens: usize,
    temp: f32,
    repeat_penalty: f32,
    retries: usize,
) !void {
    const stdout = std.io.getStdOut().writer();
    if (retries == 0) {
        _ = try runInference(allocator, pod_path, user_prompt, max_tokens, temp, repeat_penalty, false, null);
        return;
    }

    var draft = (try runInference(allocator, pod_path, user_prompt, max_tokens, temp, repeat_penalty, true, null)).?;
    var round: usize = 0;
    const owned_repair: ?[]u8 = if (repair_override == null) try resolveXxsPodPath(allocator, models_dir, "repair-reasoner") else null;
    defer if (owned_repair) |rp| allocator.free(rp);
    const repair_path = repair_override orelse owned_repair.?;
    const active_repair = if (fileExists(repair_path)) repair_path else pod_path;

    while (round < retries) : (round += 1) {
        const code = extractPythonCode(draft) orelse break;
        const err_opt = try verifyPythonCode(allocator, code);
        if (err_opt == null) {
            std.debug.print("[verify] passed (round {d})\n", .{round + 1});
            break;
        }
        const err_msg = err_opt.?;
        defer allocator.free(err_msg);
        std.debug.print("[verify] round {d}/{d} failed -> repairing...\n", .{ round + 1, retries });

        const repair_prompt = try std.fmt.allocPrint(
            allocator,
            "Original task: {s}\n\nFix this Python bug:\n{s}\n\nError:\n{s}",
            .{ user_prompt, code, err_msg },
        );
        defer allocator.free(repair_prompt);
        const repair_temp = @min(@as(f32, 0.55), temp + @as(f32, @floatFromInt(round + 1)) * 0.1);
        const next_draft = (try runInference(allocator, active_repair, repair_prompt, max_tokens, repair_temp, repeat_penalty, true, null)).?;
        allocator.free(draft);
        draft = next_draft;
    }

    try stdout.writeAll(draft);
    try stdout.writeByte('\n');
    allocator.free(draft);
}

pub fn main() !void {
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const args = try std.process.argsAlloc(allocator);
    defer std.process.argsFree(allocator, args);

    if (args.len < 2) {
        printUsage();
        return;
    }

    var explicit_model: ?[]const u8 = null;
    var subcmd: ?[]const u8 = null;
    var explicit_pod: ?[]const u8 = null;
    var explicit_lora: ?[]const u8 = null;
    var explicit_folio: ?[]const u8 = null;
    var use_scout = false;
    var use_web = false;
    var use_verify = false;
    var max_retries: usize = 4;
    var max_tokens: usize = 512;
    var explicit_temp: ?f32 = null;
    var prompt_parts = std.ArrayList([]const u8).init(allocator);
    defer prompt_parts.deinit();

    var ai: usize = 1;
    if (ai < args.len) {
        const first = args[ai];
        if (std.mem.eql(u8, first, "orca-xxs") or
            std.mem.eql(u8, first, "orca-xs") or
            std.mem.eql(u8, first, "owl") or
            std.mem.eql(u8, first, "owl-xs") or
            std.mem.eql(u8, first, "mink") or
            std.mem.eql(u8, first, "mink-xs"))
        {
            subcmd = first;
            ai += 1;
        }
    }

    while (ai < args.len) : (ai += 1) {
        const a = args[ai];
        if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            printUsage();
            return;
        } else if ((std.mem.eql(u8, a, "-m") or std.mem.eql(u8, a, "--model")) and ai + 1 < args.len) {
            ai += 1;
            explicit_model = args[ai];
        } else if (std.mem.eql(u8, a, "--pod") and ai + 1 < args.len) {
            ai += 1;
            explicit_pod = args[ai];
        } else if (std.mem.eql(u8, a, "--lora") and ai + 1 < args.len) {
            ai += 1;
            explicit_lora = args[ai];
        } else if (std.mem.eql(u8, a, "--folio") and ai + 1 < args.len) {
            ai += 1;
            explicit_folio = args[ai];
        } else if (std.mem.eql(u8, a, "--scout")) {
            use_scout = true;
        } else if (std.mem.eql(u8, a, "--update") or std.mem.eql(u8, a, "-u")) {
            force_update_models = true;
        } else if (std.mem.eql(u8, a, "--web")) {
            use_web = true;
        } else if (std.mem.eql(u8, a, "--verify")) {
            use_verify = true;
        } else if (std.mem.eql(u8, a, "--retries") and ai + 1 < args.len) {
            ai += 1;
            max_retries = try std.fmt.parseInt(usize, args[ai], 10);
            use_verify = true;
        } else if ((std.mem.eql(u8, a, "-n") or std.mem.eql(u8, a, "--max-tokens")) and ai + 1 < args.len) {
            ai += 1;
            max_tokens = try std.fmt.parseInt(usize, args[ai], 10);
        } else if (std.mem.eql(u8, a, "--temp") and ai + 1 < args.len) {
            ai += 1;
            explicit_temp = try std.fmt.parseFloat(f32, args[ai]);
        } else {
            try prompt_parts.append(a);
        }
    }

    if (subcmd == null and explicit_model == null) {
        printUsage();
        return;
    }

    const user_prompt = try std.mem.join(allocator, " ", prompt_parts.items);
    defer allocator.free(user_prompt);
    if (user_prompt.len == 0) {
        printUsage();
        return;
    }

    const models_dir = try getModelsDir(allocator);
    defer allocator.free(models_dir);
    checkModelUpgradePrompt(allocator, models_dir);
    const is_orca_xxs = if (subcmd) |sc| std.mem.eql(u8, sc, "orca-xxs") else false;
    const is_orca_xs = if (subcmd) |sc| std.mem.eql(u8, sc, "orca-xs") else false;
    const temp: f32 = explicit_temp orelse (if (is_orca_xxs or is_orca_xs) @as(f32, 0.1) else @as(f32, 0.35));
    const repeat_penalty: f32 = if (is_orca_xxs) 1.12 else 1.05;

    const active_retries: usize = if (use_verify) max_retries else 0;

    if (explicit_model) |m| {
        try runWithVerify(allocator, models_dir, m, null, user_prompt, max_tokens, temp, repeat_penalty, active_retries);
        return;
    }

    const sc = subcmd.?;
    if (is_orca_xxs) {
        var web_prompt_buf: ?[]u8 = null;
        defer if (web_prompt_buf) |b| allocator.free(b);
        if (use_web) {
            if (fetchWebGrounding(allocator, user_prompt)) |web_ctx| {
                defer allocator.free(web_ctx);
                std.debug.print("[orca-xxs web scout] grounded ({d} bytes)\n", .{web_ctx.len});
                web_prompt_buf = try std.fmt.allocPrint(
                    allocator,
                    "[Web Scout]\n{s}\n\nRequest: {s}",
                    .{ web_ctx, user_prompt },
                );
            } else {
                std.debug.print("[orca-xxs web scout] no snippet found; continuing offline\n", .{});
            }
        }
        const effective_prompt = web_prompt_buf orelse user_prompt;

        if (explicit_pod) |pod| {
            const pod_path = try resolveXxsPodPath(allocator, models_dir, pod);
            defer allocator.free(pod_path);
            if (fileExists(pod_path)) {
                _ = try runInference(allocator, pod_path, effective_prompt, max_tokens, temp, repeat_penalty, false, null);
                return;
            }
            const base_path = try ensureModelFile(allocator, models_dir, "orca-xxs-70m-q8_0.gguf");
            defer allocator.free(base_path);
            _ = try runInference(allocator, base_path, effective_prompt, max_tokens, temp, repeat_penalty, false, null);
            return;
        }

        for (KNOWN_XXS_PODS) |known_pod| {
            const kp_path = try resolveXxsPodPath(allocator, models_dir, known_pod);
            allocator.free(kp_path);
        }

        const lead_path = try resolveXxsPodPath(allocator, models_dir, "lead");
        defer allocator.free(lead_path);
        if (fileExists(lead_path)) {
            const lead_out = (try runInference(allocator, lead_path, user_prompt, 32, 0.0, repeat_penalty, true, null)).?;
            defer allocator.free(lead_out);

            const pod = extractRoutePod(lead_out) orelse "general";
            if (std.mem.eql(u8, pod, "reasoner")) {
                const reasoner_path = try resolveXxsPodPath(allocator, models_dir, "reasoner");
                defer allocator.free(reasoner_path);
                if (fileExists(reasoner_path)) {
                    std.debug.print("[orca-xxs] routed -> reasoner -> general\n", .{});
                    const plan = (try runInference(allocator, reasoner_path, effective_prompt, max_tokens, temp, repeat_penalty, true, null)).?;
                    defer allocator.free(plan);

                    const general_path = try resolveXxsPodPath(allocator, models_dir, "general");
                    defer allocator.free(general_path);
                    if (fileExists(general_path)) {
                        const handoff_prompt = try std.fmt.allocPrint(
                            allocator,
                            "Request: {s}\n\nPlan:\n{s}\n\nProvide a clear, concise final answer following the plan.",
                            .{ effective_prompt, plan },
                        );
                        defer allocator.free(handoff_prompt);
                        _ = try runInference(allocator, general_path, handoff_prompt, max_tokens, temp, repeat_penalty, false, null);
                    } else {
                        const stdout = std.io.getStdOut().writer();
                        try stdout.writeAll(plan);
                        try stdout.writeByte('\n');
                    }
                    return;
                }
            }

            const pod_path = try resolveXxsPodPath(allocator, models_dir, pod);
            defer allocator.free(pod_path);
            if (fileExists(pod_path)) {
                std.debug.print("[orca-xxs] routed -> {s}\n", .{pod});
                _ = try runInference(allocator, pod_path, effective_prompt, max_tokens, temp, repeat_penalty, false, null);
            } else {
                const base_path = try ensureModelFile(allocator, models_dir, "orca-xxs-70m-q8_0.gguf");
                defer allocator.free(base_path);
                std.debug.print("[orca-xxs] routed -> {s} (pod not installed; using orca-xxs-70m-q8_0.gguf)\n", .{pod});
                _ = try runInference(allocator, base_path, effective_prompt, max_tokens, temp, repeat_penalty, false, null);
            }
            return;
        }

        const base_path = try ensureModelFile(allocator, models_dir, "orca-xxs-70m-q8_0.gguf");
        defer allocator.free(base_path);
        _ = try runInference(allocator, base_path, effective_prompt, max_tokens, temp, repeat_penalty, false, null);
        return;
    }

    if (std.mem.eql(u8, sc, "orca-xs")) {
        const xs_repair_path = try ensureModelFile(allocator, models_dir, "orca-xs-repair-reasoner-135m-q4_k_m.gguf");
        defer allocator.free(xs_repair_path);

        if (explicit_pod) |pod| {
            const pod_name = try std.fmt.allocPrint(allocator, "orca-xs-{s}-135m-q4_k_m.gguf", .{pod});
            defer allocator.free(pod_name);
            const pod_path = try ensureModelFile(allocator, models_dir, pod_name);
            defer allocator.free(pod_path);
            if (fileExists(pod_path)) {
                try runWithVerify(allocator, models_dir, pod_path, xs_repair_path, user_prompt, max_tokens, temp, repeat_penalty, active_retries);
                return;
            }
            const fallback_path = try ensureModelFile(allocator, models_dir, "orca-xs-pod-0-135m-q4_k_m.gguf");
            defer allocator.free(fallback_path);
            try runWithVerify(allocator, models_dir, fallback_path, xs_repair_path, user_prompt, max_tokens, temp, repeat_penalty, active_retries);
            return;
        }

        const xs_lead_path = try ensureModelFile(allocator, models_dir, "orca-xs-lead-135m-q4_k_m.gguf");
        defer allocator.free(xs_lead_path);
        if (fileExists(xs_lead_path)) {
            const lead_out = (try runInference(allocator, xs_lead_path, user_prompt, 32, 0.0, repeat_penalty, true, null)).?;
            defer allocator.free(lead_out);
            const routed = extractRoutePod(lead_out) orelse "pod-0";
            const pod_name = try std.fmt.allocPrint(allocator, "orca-xs-{s}-135m-q4_k_m.gguf", .{routed});
            defer allocator.free(pod_name);
            const pod_path = try ensureModelFile(allocator, models_dir, pod_name);
            defer allocator.free(pod_path);
            if (fileExists(pod_path)) {
                std.debug.print("[orca-xs] routed -> {s}\n", .{routed});
                try runWithVerify(allocator, models_dir, pod_path, xs_repair_path, user_prompt, max_tokens, temp, repeat_penalty, active_retries);
                return;
            }
        }
        const fallback_path = try ensureModelFile(allocator, models_dir, "orca-xs-pod-0-135m-q4_k_m.gguf");
        defer allocator.free(fallback_path);
        try runWithVerify(allocator, models_dir, fallback_path, xs_repair_path, user_prompt, max_tokens, temp, repeat_penalty, active_retries);
        return;
    }

    if (std.mem.eql(u8, sc, "owl") or std.mem.eql(u8, sc, "owl-xs")) {
        const model_path = try ensureModelFile(allocator, models_dir, "owl-xs-135m-q4_k_m.gguf");
        defer allocator.free(model_path);
        const folio = explicit_folio orelse detectOwlFolio(user_prompt);
        const folder = try std.fmt.allocPrint(allocator, "owl-xs-135m.folio-{s}", .{folio});
        defer allocator.free(folder);
        const lora_dir = try ensureLoraDir(allocator, models_dir, "owl_xs_loras", "v0.8.0", folder);
        defer if (lora_dir) |ld| allocator.free(ld);
        if (lora_dir != null) {
            std.debug.print("[owl-xs] folio -> {s}\n", .{folio});
        }
        _ = try runInference(allocator, model_path, user_prompt, max_tokens, temp, repeat_penalty, false, lora_dir);
        return;
    }

    var mink_lora_dir: ?[]u8 = null;
    defer if (mink_lora_dir) |ld| allocator.free(ld);
    if (!use_scout) {
        if (explicit_lora orelse detectMinkLora(user_prompt)) |dom| {
            const folder = try std.fmt.allocPrint(allocator, "tiny-builder-135m.{s}", .{dom});
            defer allocator.free(folder);
            mink_lora_dir = try ensureLoraDir(allocator, models_dir, "wave1_loras", "v0.6.5", folder);
            if (mink_lora_dir != null) {
                std.debug.print("[mink-xs] Wave 1 LoRA -> {s}\n", .{dom});
            }
        }
    }

    // Wave 1 LoRAs were trained on the frozen SmolLM2-135M-Instruct base (mink-xs-scout);
    // general Python/coding without a Wave 1 LoRA uses mink-xs-builder-135m.
    const model_name = if (use_scout or mink_lora_dir != null)
        "mink-xs-scout-135m-q4_k_m.gguf"
    else
        "mink-xs-builder-135m-q4_k_m.gguf";
    const model_path = try ensureModelFile(allocator, models_dir, model_name);
    defer allocator.free(model_path);

    const mink_temp: f32 = if (explicit_temp) |t| t else 0.10;
    _ = try runInference(allocator, model_path, user_prompt, max_tokens, mink_temp, repeat_penalty, false, mink_lora_dir);
}
