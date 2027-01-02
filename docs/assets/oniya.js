/*
 * Oniya UI v0.5.3 — Micro progressive-enhancement JS (Zero dependencies, Light DOM)
 * Handles native <dialog>, tabs (with arrow-key nav), dropdown Escape/click-outside,
 * Cmd/Ctrl+K command palette, theme/palette toggles, toasts, and delegated Oniya.on().
 */
(() => {
  const getRegion = () => {
    let el = document.querySelector(".on-toast-region");
    if (!el) {
      el = document.createElement("div");
      el.className = "on-toast-region";
      el.setAttribute("role", "status");
      el.setAttribute("aria-live", "polite");
      document.body.appendChild(el);
    }
    return el;
  };

  const activateTab = (tab) => {
    const list = tab.closest(".on-tabs");
    if (list) {
      list.querySelectorAll(".on-tab").forEach((t) => t.setAttribute("aria-selected", String(t === tab)));
    }
    const group = tab.dataset.onGroup;
    if (group && tab.dataset.onPanel) {
      document.querySelectorAll(`[data-on-tabpanel="${group}"]`).forEach((p) => {
        p.hidden = p.id !== tab.dataset.onPanel;
      });
    }
  };

  const THEME_KEY = "on-theme";
  const readTheme = () => {
    try {
      const v = localStorage.getItem(THEME_KEY);
      return v === "light" || v === "dark" ? v : null;
    } catch {
      return null;
    }
  };
  const writeTheme = (theme) => {
    try {
      if (theme === "light" || theme === "dark") localStorage.setItem(THEME_KEY, theme);
      else localStorage.removeItem(THEME_KEY);
    } catch {
      // ignore storage errors
    }
  };
  const applyTheme = (theme) => {
    if (theme === "light" || theme === "dark") {
      document.documentElement.setAttribute("data-on-theme", theme);
    } else {
      document.documentElement.removeAttribute("data-on-theme");
    }
  };

  // Auto-generate OTP inputs for empty .on-m-pin[data-length="4|6|8"]
  const initPins = () => {
    document.querySelectorAll(".on-m-pin[data-length]").forEach((el) => {
      if (el.children.length > 0) return;
      const len = Math.max(1, Math.min(12, parseInt(el.dataset.length, 10) || 4));
      for (let i = 1; i <= len; i++) {
        const inp = document.createElement("input");
        inp.type = "text";
        inp.inputMode = "numeric";
        inp.maxLength = 1;
        inp.placeholder = "•";
        inp.setAttribute("aria-label", `Digit ${i}`);
        el.appendChild(inp);
      }
    });
  };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initPins);
  else initPins();

  // Restore saved theme & preset immediately on load
  const savedTheme = readTheme();
  if (savedTheme) applyTheme(savedTheme);
  try {
    const savedPreset = localStorage.getItem("on-preset");
    if (savedPreset) document.documentElement.setAttribute("data-on-preset", savedPreset);
  } catch {}

  window.Oniya = {
    toast(message, opt = 3000) {
      const ms = typeof opt === "number" ? opt : (opt && opt.ms) || (opt?.variant === "danger" ? 7000 : 3000);
      const item = document.createElement("div");
      item.className = "on-toast";
      if (opt && opt.variant) item.dataset.variant = opt.variant;
      item.textContent = message;
      getRegion().appendChild(item);
      setTimeout(() => item.remove(), ms);
    },
    getTheme() {
      const attr = document.documentElement.getAttribute("data-on-theme");
      if (attr === "light" || attr === "dark") return attr;
      return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    },
    setTheme(theme) {
      applyTheme(theme);
      writeTheme(theme);
    },
    setPalette(palette) {
      if (!palette || palette === "zinc") {
        document.documentElement.removeAttribute("data-on-palette");
      } else {
        document.documentElement.setAttribute("data-on-palette", palette);
      }
    },
    getPreset() {
      return document.documentElement.getAttribute("data-on-preset") || "default";
    },
    setPreset(preset) {
      if (!preset || preset === "default") {
        document.documentElement.removeAttribute("data-on-preset");
        try { localStorage.removeItem("on-preset"); } catch {}
      } else {
        document.documentElement.setAttribute("data-on-preset", preset);
        try { localStorage.setItem("on-preset", preset); } catch {}
      }
    },
    getPlatform() {
      return document.documentElement.getAttribute("data-on-platform") || "auto";
    },
    setPlatform(plat) {
      if (!plat || plat === "auto") {
        document.documentElement.removeAttribute("data-on-platform");
      } else {
        document.documentElement.setAttribute("data-on-platform", plat);
      }
    },
    on(eventName, selector, handler) {
      const listener = (event) => {
        const target = event.target && event.target.closest ? event.target.closest(selector) : null;
        if (target) handler(event, target);
      };
      document.addEventListener(eventName, listener);
      return () => document.removeEventListener(eventName, listener);
    },
  };

  document.addEventListener("click", (e) => {
    // Close open dropdown menus when clicking outside
    document.querySelectorAll("details.on-menu[open]").forEach((menu) => {
      if (!menu.contains(e.target)) menu.removeAttribute("open");
    });

    const openBtn = e.target.closest("[data-on-open]");
    if (openBtn) {
      const target = document.getElementById(openBtn.dataset.onOpen);
      if (target && typeof target.showModal === "function") target.showModal();
      return;
    }

    const closeBtn = e.target.closest("[data-on-close]");
    if (closeBtn) {
      const dialog = closeBtn.closest("dialog");
      if (dialog) dialog.close();
      return;
    }

    const tab = e.target.closest(".on-tab");
    if (tab && !tab.dataset.group) {
      activateTab(tab);
      return;
    }

    const segBtn = e.target.closest(".on-m-segmented button");
    if (segBtn) {
      segBtn.closest(".on-m-segmented").querySelectorAll("button").forEach((b) => {
        b.setAttribute("aria-pressed", String(b === segBtn));
      });
      return;
    }

    const stepBtn = e.target.closest(".on-m-stepper button");
    if (stepBtn) {
      const box = stepBtn.closest(".on-m-stepper");
      const out = box && box.querySelector("output");
      if (out) {
        const cur = parseInt(out.textContent, 10) || 0;
        const txt = stepBtn.textContent.trim();
        const next = txt === "+" ? cur + 1 : Math.max(0, cur - 1);
        out.textContent = String(next);
      }
      return;
    }

    const mobChip = e.target.closest(".on-m-chipbar .on-chip");
    if (mobChip) {
      mobChip.closest(".on-m-chipbar").querySelectorAll(".on-chip").forEach((c) => {
        c.dataset.selected = String(c === mobChip);
      });
      return;
    }

    const tbItem = e.target.closest(".on-tabbar-item");
    if (tbItem && tbItem.getAttribute("href") === "#") {
      e.preventDefault();
      tbItem.closest(".on-tabbar, .on-m-rail")?.querySelectorAll(".on-tabbar-item").forEach((a) => {
        if (a === tbItem) a.setAttribute("aria-current", "page");
        else a.removeAttribute("aria-current");
      });
      return;
    }

    const themeBtn = e.target.closest("[data-on-theme-toggle]");
    if (themeBtn) {
      const cur = window.Oniya.getTheme();
      const next = cur === "dark" ? "light" : "dark";
      window.Oniya.setTheme(next);
    }
  });

  document.addEventListener("input", (e) => {
    const pin = e.target && e.target.closest ? e.target.closest(".on-m-pin input") : null;
    if (pin && pin.value.length === 1) {
      const next = pin.nextElementSibling;
      if (next && next.tagName === "INPUT") next.focus();
    }
  });

  document.addEventListener("keydown", (e) => {
    const pin = e.target && e.target.closest ? e.target.closest(".on-m-pin input") : null;
    if (pin && e.key === "Backspace" && !pin.value) {
      const prev = pin.previousElementSibling;
      if (prev && prev.tagName === "INPUT") prev.focus();
    }
    // Auto-detect mobile platform if not explicitly set
    if (!document.documentElement.hasAttribute("data-on-platform")) {
      const ua = navigator.userAgent || "";
      if (/iPhone|iPad|iPod/i.test(ua)) document.documentElement.setAttribute("data-on-platform", "ios");
      else if (/Android/i.test(ua)) document.documentElement.setAttribute("data-on-platform", "android");
    }
    // Cmd/Ctrl + K opens first command palette on the page
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      const cmd = document.querySelector("dialog.on-cmd");
      if (cmd && typeof cmd.showModal === "function") {
        e.preventDefault();
        if (cmd.open) cmd.close();
        else cmd.showModal();
      }
      return;
    }

    // Escape closes open dropdown menus
    if (e.key === "Escape") {
      document.querySelectorAll("details.on-menu[open]").forEach((menu) => menu.removeAttribute("open"));
      return;
    }

    // Arrow key navigation on .on-tabs
    const tab = e.target.closest && e.target.closest(".on-tab");
    if (tab && (e.key === "ArrowRight" || e.key === "ArrowLeft")) {
      const tabs = [...tab.closest(".on-tabs").querySelectorAll(".on-tab")];
      const idx = tabs.indexOf(tab);
      if (idx === -1) return;
      e.preventDefault();
      const next = tabs[(idx + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length];
      next.focus();
      activateTab(next);
    }
  });
})();
