/* oniya-select.js — Zero-Dependency Searchable Multi-Select & Combobox (MIT) */
(function (root) {
  "use strict";

  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function normOpts(list) {
    return (list || []).map(function (o) {
      if (typeof o === "string" || typeof o === "number") return { value: String(o), label: String(o) };
      return { value: String(o.value != null ? o.value : o.id != null ? o.id : o.label), label: String(o.label != null ? o.label : o.name != null ? o.name : o.value) };
    });
  }

  function create(el, opts) {
    if (typeof el === "string") el = document.querySelector(el);
    if (!el) return null;
    if (el._onSelect) el._onSelect.destroy();

    opts = opts || {};
    var nativeSel = el.tagName === "SELECT" ? el : null;
    var mount = el;

    if (nativeSel) {
      mount = document.createElement("div");
      nativeSel.style.display = "none";
      nativeSel.parentNode.insertBefore(mount, nativeSel.nextSibling);
      if (opts.multiple == null) opts.multiple = nativeSel.multiple;
      if (!opts.options) {
        opts.options = Array.prototype.map.call(nativeSel.options, function (o) {
          return { value: o.value, label: o.textContent };
        });
      }
      if (opts.value == null) {
        var selVals = Array.prototype.filter.call(nativeSel.options, function (o) { return o.selected; }).map(function (o) { return o.value; });
        opts.value = opts.multiple ? selVals : (selVals[0] || "");
      }
    }

    var multiple = opts.multiple === true || el.dataset.multiple === "true";
    var creatable = opts.creatable === true || el.dataset.creatable === "true";
    var placeholder = opts.placeholder || el.dataset.placeholder || "Select...";
    var options = normOpts(opts.options || (el.dataset.options ? JSON.parse(el.dataset.options) : []));
    var selected = [];
    if (Array.isArray(opts.value)) selected = opts.value.map(String);
    else if (opts.value != null && opts.value !== "") selected = [String(opts.value)];

    var open = false, query = "", activeIdx = -1, timer = 0;

    var wrap = document.createElement("div");
    wrap.style.position = "relative";

    var box = document.createElement("div");
    box.className = "on-input";
    box.style.cssText = "display:flex;flex-wrap:wrap;align-items:center;gap:0.3rem;min-height:2.4rem;height:auto;padding:0.3rem 0.55rem;cursor:text";

    var input = document.createElement("input");
    input.type = "text";
    input.placeholder = placeholder;
    input.style.cssText = "border:0;outline:0;background:transparent;color:inherit;font:inherit;flex:1;min-width:6rem;padding:0.15rem 0";
    input.setAttribute("role", "combobox");
    input.setAttribute("aria-expanded", "false");

    var menu = document.createElement("div");
    menu.className = "on-card on-stack";
    menu.style.cssText = "position:absolute;left:0;right:0;top:calc(100% + 4px);z-index:60;max-height:14rem;overflow:auto;padding:0.25rem;gap:2px;box-shadow:0 10px 25px -5px rgba(0,0,0,0.12);display:none";

    wrap.appendChild(box);
    wrap.appendChild(menu);
    mount.innerHTML = "";
    mount.appendChild(wrap);

    function syncNative() {
      if (!nativeSel) return;
      Array.prototype.forEach.call(nativeSel.options, function (o) {
        o.selected = selected.indexOf(o.value) !== -1;
      });
      nativeSel.dispatchEvent(new Event("change", { bubbles: true }));
    }

    function emit() {
      syncNative();
      var items = selected.map(function (v) {
        return options.find(function (o) { return o.value === v; }) || { value: v, label: v };
      });
      el.dispatchEvent(new CustomEvent("on:select:change", {
        detail: { value: multiple ? selected.slice() : (selected[0] || ""), values: selected.slice(), items: items }
      }));
    }

    function filtered() {
      var q = query.trim().toLowerCase();
      var list = q ? options.filter(function (o) { return o.label.toLowerCase().indexOf(q) !== -1 || o.value.toLowerCase().indexOf(q) !== -1; }) : options.slice();
      if (creatable && q && !list.some(function (o) { return o.value.toLowerCase() === q || o.label.toLowerCase() === q; })) {
        list.push({ value: query.trim(), label: 'Create "' + query.trim() + '"', _create: true, _raw: query.trim() });
      }
      return list;
    }

    function choose(opt) {
      var val = opt._create ? opt._raw : opt.value;
      if (opt._create && !options.some(function (o) { return o.value === val; })) {
        options.push({ value: val, label: val });
      }
      if (multiple) {
        var idx = selected.indexOf(val);
        if (idx === -1) selected.push(val);
        else selected.splice(idx, 1);
        query = "";
        input.value = "";
      } else {
        selected = [val];
        query = "";
        open = false;
      }
      renderBox();
      renderMenu();
      emit();
    }

    function renderBox() {
      box.innerHTML = "";
      if (multiple) {
        selected.forEach(function (val) {
          var found = options.find(function (o) { return o.value === val; });
          var chip = document.createElement("span");
          chip.className = "on-badge";
          chip.setAttribute("data-variant", "accent");
          chip.style.gap = "0.3rem";
          chip.innerHTML = esc(found ? found.label : val) + ' <button type="button" aria-label="Remove" style="border:0;background:none;color:inherit;cursor:pointer;padding:0;font:inherit;line-height:1;display:inline-flex;align-items:center"><i class="on-icon on-icon-x" style="width:0.85em;height:0.85em" aria-hidden="true"></i></button>';
          chip.querySelector("button").addEventListener("click", function (e) {
            e.stopPropagation();
            selected = selected.filter(function (v) { return v !== val; });
            renderBox();
            renderMenu();
            emit();
          });
          box.appendChild(chip);
        });
        input.placeholder = selected.length ? "" : placeholder;
      } else {
        var cur = selected[0] ? options.find(function (o) { return o.value === selected[0]; }) : null;
        if (!open) input.value = cur ? cur.label : (selected[0] || "");
      }
      box.appendChild(input);
    }

    function renderMenu() {
      menu.style.display = open ? "flex" : "none";
      input.setAttribute("aria-expanded", open ? "true" : "false");
      if (!open) return;
      var list = filtered();
      if (activeIdx >= list.length) activeIdx = list.length - 1;
      menu.innerHTML = "";
      if (!list.length) {
        var empty = document.createElement("div");
        empty.className = "on-text-xs on-muted";
        empty.style.padding = "0.4rem 0.6rem";
        empty.textContent = "No matches";
        menu.appendChild(empty);
        return;
      }
      list.forEach(function (opt, idx) {
        var isSel = !opt._create && selected.indexOf(opt.value) !== -1;
        var btn = document.createElement("button");
        btn.type = "button";
        btn.style.cssText = "border:0;border-radius:var(--on-radius-sm);padding:0.42rem 0.65rem;font:inherit;font-size:0.875rem;color:var(--on-fg);cursor:pointer;display:flex;align-items:center;justify-content:space-between;width:100%;text-align:left;background:" + (idx === activeIdx ? "var(--on-surface-muted)" : "transparent");
        btn.innerHTML = "<span>" + esc(opt.label) + "</span>" + (isSel ? '<i class="on-icon on-icon-check" style="color:var(--on-primary)" aria-hidden="true"></i>' : "");
        btn.addEventListener("mouseenter", function () { btn.style.background = "var(--on-surface-muted)"; });
        btn.addEventListener("mouseleave", function () { if (idx !== activeIdx) btn.style.background = "transparent"; });
        btn.addEventListener("mousedown", function (e) { e.preventDefault(); choose(opt); });
        menu.appendChild(btn);
      });
    }

    box.addEventListener("click", function () {
      open = true;
      activeIdx = -1;
      if (!multiple) input.value = query;
      input.focus();
      renderMenu();
    });

    input.addEventListener("focus", function () {
      if (!open) {
        open = true;
        activeIdx = -1;
        if (!multiple) input.value = query;
        renderMenu();
      }
    });

    input.addEventListener("input", function () {
      query = input.value;
      open = true;
      activeIdx = -1;
      if (typeof opts.loadOptions === "function") {
        clearTimeout(timer);
        timer = setTimeout(function () {
          Promise.resolve(opts.loadOptions(query)).then(function (res) {
            options = normOpts(res);
            renderMenu();
          });
        }, 180);
      } else {
        renderMenu();
      }
    });

    input.addEventListener("keydown", function (e) {
      var list = filtered();
      if (e.key === "ArrowDown") { e.preventDefault(); open = true; activeIdx = activeIdx < list.length - 1 ? activeIdx + 1 : 0; renderMenu(); }
      else if (e.key === "ArrowUp") { e.preventDefault(); open = true; activeIdx = activeIdx > 0 ? activeIdx - 1 : list.length - 1; renderMenu(); }
      else if (e.key === "Enter" && open && list[activeIdx >= 0 ? activeIdx : 0]) { e.preventDefault(); choose(list[activeIdx >= 0 ? activeIdx : 0]); }
      else if (e.key === "Escape") { open = false; activeIdx = -1; renderBox(); renderMenu(); }
      else if (e.key === "Backspace" && multiple && !input.value && selected.length) {
        selected.pop();
        renderBox();
        renderMenu();
        emit();
      }
    });

    function onDocClick(e) {
      if (!wrap.contains(e.target)) {
        open = false;
        query = "";
        renderBox();
        renderMenu();
      }
    }
    document.addEventListener("click", onDocClick);

    renderBox();

    var api = {
      getValue: function () { return multiple ? selected.slice() : (selected[0] || ""); },
      setValue: function (v) { selected = Array.isArray(v) ? v.map(String) : (v ? [String(v)] : []); renderBox(); renderMenu(); emit(); },
      setOptions: function (next) { options = normOpts(next); renderBox(); renderMenu(); },
      destroy: function () {
        clearTimeout(timer);
        document.removeEventListener("click", onDocClick);
        if (nativeSel) { mount.remove(); nativeSel.style.display = ""; }
        delete el._onSelect;
      }
    };
    el._onSelect = api;
    return api;
  }

  function refresh(scope) {
    (scope || document).querySelectorAll("[data-on-select]").forEach(function (el) {
      if (!el._onSelect) create(el);
    });
  }

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", function () { refresh(); });
    else refresh();
    document.addEventListener("on:refresh", function (e) { refresh(e.target); });
  }

  root.OniyaSelect = { create: create, refresh: refresh };
})(typeof window !== "undefined" ? window : globalThis);
