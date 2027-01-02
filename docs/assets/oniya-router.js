/*
 * Oniya Router v0.5.3 — Zero-dependency opt-in micro router for HTML & .oniya.md pages.
 * Supports hash mode (#/path, works on GitHub Pages/PWA/Tauri/Capacitor) and history mode.
 */
(() => {
  const routes = new Map();
  let viewEl = null;
  let mode = "hash";
  let notFound = null;
  let started = false;
  let defaultTransition = "push";
  let fetchFallback = true;
  let useViewTransition = false;
  let suppressHashResolve = false;
  const historyStack = [];
  const RT_CLASSES = ["on-fade-in", "on-rt-fade", "on-rt-push-in", "on-rt-push-back", "on-rt-slide", "on-rt-zoom", "on-rt-sheet"];

  const norm = (p) => {
    const clean = String(p || "/").replace(/^#/, "").split("?")[0].trim();
    if (!clean || clean === "/") return "/";
    return "/" + clean.replace(/^\/+|\/+$/g, "");
  };

  const isRouteHash = (h) => !h || h === "#" || h.startsWith("#/");

  const currentPath = () => {
    if (mode === "history") return norm(location.pathname);
    return isRouteHash(location.hash) ? norm(location.hash || "/") : "/";
  };

  const setActiveLinks = (path) => {
    document.querySelectorAll("[data-on-link]").forEach((a) => {
      const target = norm(a.dataset.onLink || a.getAttribute("href") || "/");
      if (target === path) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
  };

  const transitionClass = (kind, dir) => {
    const t = kind || defaultTransition;
    if (t === "none") return "";
    if (t === "fade") return "on-rt-fade";
    if (t === "zoom") return "on-rt-zoom";
    if (t === "sheet") return "on-rt-sheet";
    if (t === "slide" || t === "push") return dir === "back" ? "on-rt-push-back" : "on-rt-push-in";
    return "on-fade-in";
  };

  const renderHtml = (html, path, opt = {}) => {
    if (!viewEl) return;
    const prevIdx = historyStack.indexOf(path);
    let dir = opt.dir || "forward";
    if (!opt.dir) {
      if (prevIdx !== -1 && prevIdx < historyStack.length - 1) {
        dir = "back";
        historyStack.length = prevIdx + 1;
      } else if (historyStack[historyStack.length - 1] !== path) {
        historyStack.push(path);
      }
    }
    const cls = transitionClass(opt.transition, dir);
    const apply = () => {
      viewEl.classList.remove(...RT_CLASSES);
      viewEl.innerHTML = html;
      void viewEl.offsetWidth;
      if (cls) viewEl.classList.add(cls);
      setActiveLinks(path);
      window.dispatchEvent(new CustomEvent("oniya:route", { detail: { path, dir, transition: opt.transition || defaultTransition } }));
    };
    if (useViewTransition && document.startViewTransition && cls && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      document.startViewTransition(apply);
    } else {
      apply();
    }
  };

  const compileMd = (src) => {
    if (window.OniyaEmbed && typeof window.OniyaEmbed.render === "function") {
      return window.OniyaEmbed.render(src).html || "";
    }
    const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    return String(src || "")
      .replace(/^---[\s\S]*?---\n?/, "")
      .split("\n")
      .map((l) => {
        const t = l.trim();
        if (!t) return "";
        if (t.startsWith("# ")) return `<h1 class="on-heading">${esc(t.slice(2))}</h1>`;
        if (t.startsWith("## ")) return `<h2 class="on-subheading">${esc(t.slice(3))}</h2>`;
        if (t.startsWith("- ")) return `<p class="on-text-sm" style="margin:0">&bull; ${esc(t.slice(2))}</p>`;
        return `<p class="on-text" style="margin:0">${esc(t)}</p>`;
      })
      .join("\n");
  };

  function matchRoute(p) {
    if (routes.has(p)) return { entry: routes.get(p), params: {} };
    const parts = p.split("/");
    for (const [pattern, entry] of routes.entries()) {
      if (!pattern.includes(":")) continue;
      const pParts = pattern.split("/");
      if (pParts.length !== parts.length) continue;
      const params = {};
      let ok = true;
      for (let i = 0; i < pParts.length; i++) {
        if (pParts[i].startsWith(":")) params[pParts[i].slice(1)] = decodeURIComponent(parts[i]);
        else if (pParts[i] !== parts[i]) { ok = false; break; }
      }
      if (ok) return { entry, params };
    }
    return null;
  }

  async function resolve(path, opt = {}) {
    const p = norm(path);
    const matched = matchRoute(p);
    if (matched) {
      const entry = matched.entry;
      if (typeof entry === "function") return renderHtml(await entry(p, matched.params), p, opt);
      if (entry && typeof entry === "object" && typeof entry.md === "string") {
        return renderHtml(compileMd(entry.md), p, opt);
      }
      return renderHtml(String(entry), p, opt);
    }

    if (fetchFallback) {
      const fetchTarget = p === "/" ? "index.html" : p.replace(/^\//, "");
      try {
        const res = await fetch(fetchTarget);
        if (!res.ok) throw new Error("not found");
        const text = await res.text();
        if (/\.md$/i.test(fetchTarget)) return renderHtml(compileMd(text), p, opt);
        const doc = new DOMParser().parseFromString(text, "text/html");
        const main = doc.querySelector("main") || doc.body;
        return renderHtml(main ? main.innerHTML : text, p, opt);
      } catch {}
    }
    if (typeof notFound === "function") return renderHtml(await notFound(p), p, opt);
    if (routes.has("/404")) return resolve("/404", opt);
    return renderHtml(
      `<section class="on-card on-stack on-gap-2"><h1 class="on-heading">404</h1><p class="on-muted on-text-sm" style="margin:0">No route found for <code>${p}</code>.</p><a class="on-btn" data-size="sm" data-on-link href="#/">Go home</a></section>`,
      p,
      opt
    );
  }

  function go(path, opts = {}) {
    const p = norm(path);
    if (mode === "history") {
      if (opts.replace) history.replaceState(null, "", p);
      else history.pushState(null, "", p);
    } else {
      const hash = "#" + p;
      if (opts.replace) {
        suppressHashResolve = true;
        location.replace(hash);
      } else if (location.hash !== hash) {
        suppressHashResolve = true;
        location.hash = hash;
      }
    }
    resolve(p, { transition: opts.transition, dir: opts.dir });
    if (!opts.keepScroll) window.scrollTo(0, 0);
  }

  function back() {
    if (history.length > 1) history.back();
    else go("/", { dir: "back" });
  }

  function start(opts = {}) {
    viewEl = opts.view || document.querySelector("[data-on-view]");
    if (!viewEl) return;
    mode = opts.mode || viewEl.dataset.onRouter || "hash";
    defaultTransition = opts.transition || viewEl.dataset.onTransition || "push";
    if (opts.fetchFallback === false) fetchFallback = false;
    if (opts.viewTransition === true) useViewTransition = true;
    if (opts.notFound) notFound = opts.notFound;
    if (!started) {
      started = true;
      document.addEventListener("click", (e) => {
        const a = e.target.closest("[data-on-link]");
        if (!a || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
        const href = a.dataset.onLink || a.getAttribute("href");
        if (!href || /^https?:\/\//i.test(href)) return;
        e.preventDefault();
        go(href, { transition: a.dataset.onTransition });
      });
      window.addEventListener(mode === "history" ? "popstate" : "hashchange", () => {
        if (suppressHashResolve) { suppressHashResolve = false; return; }
        if (mode === "hash" && !isRouteHash(location.hash)) return;
        resolve(currentPath());
      });
    }
    resolve(currentPath(), { transition: "fade" });
  }

  window.OniyaRouter = {
    register(path, handler) {
      routes.set(norm(path), handler);
      return window.OniyaRouter;
    },
    go,
    back,
    start,
    currentPath,
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => {
      if (document.querySelector("[data-on-view]:not([data-on-manual])")) start();
    });
  } else if (document.querySelector("[data-on-view]:not([data-on-manual])")) {
    start();
  }
})();
