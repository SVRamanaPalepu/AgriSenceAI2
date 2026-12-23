/* AgriSenceAI front-end: mobile nav, form validation, sample presets, assistant chat. No external libraries. */
(function () {
  "use strict";
  var csrf = (document.querySelector('meta[name="csrf-token"]') || {}).content || "";

  // ---- mobile navigation
  var toggle = document.getElementById("nav-toggle"), nav = document.getElementById("main-nav");
  if (toggle && nav) {
    toggle.addEventListener("click", function () {
      var open = nav.classList.toggle("open");
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
    });
  }

  // ---- confirm dialogs for destructive forms
  document.querySelectorAll("form[data-confirm]").forEach(function (f) {
    f.addEventListener("submit", function (e) { if (!window.confirm(f.dataset.confirm)) e.preventDefault(); });
  });

  // ---- crop form: client-side validation (the server validates again) and sample presets
  var cropForm = document.getElementById("crop-form");
  if (cropForm) {
    var inputs = Array.prototype.slice.call(cropForm.querySelectorAll("input[data-key]"));
    function check(input) {
      var err = cropForm.querySelector('[data-error-for="' + input.name + '"]');
      var raw = input.value.trim().replace(",", "."), msg = "";
      var min = parseFloat(input.dataset.min), max = parseFloat(input.dataset.max), name = input.dataset.label;
      if (raw === "") msg = "Please enter " + name + ".";
      else if (!/^-?(\d+(\.\d*)?|\.\d+)$/.test(raw)) msg = name + " must be a plain number (for example 42 or 6.5).";
      else if (parseFloat(raw) < min || parseFloat(raw) > max) msg = name + " should be between " + min + " and " + max + (input.dataset.unit ? " " + input.dataset.unit : "") + ".";
      input.classList.toggle("invalid", !!msg);
      input.setAttribute("aria-invalid", msg ? "true" : "false");
      if (err) err.textContent = msg;
      return !msg;
    }
    inputs.forEach(function (i) { i.addEventListener("blur", function () { check(i); }); });
    cropForm.addEventListener("submit", function (e) {
      var ok = true, first = null;
      inputs.forEach(function (i) { if (!check(i)) { ok = false; first = first || i; } });
      if (!ok) { e.preventDefault(); first.focus(); }
    });
    var presets = {};
    try { presets = JSON.parse(cropForm.dataset.presets || "{}"); } catch (e) { presets = {}; }
    document.querySelectorAll("[data-preset]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var p = presets[btn.dataset.preset]; if (!p) return;
        inputs.forEach(function (i) { if (p[i.name] !== undefined) { i.value = p[i.name]; check(i); } });
      });
    });
  }

  // ---- assistant chat
  var log = document.getElementById("chat-log"), form = document.getElementById("chat-form");
  if (log && form) {
    var input = form.querySelector("input[name=message]"), sendBtn = form.querySelector("button[type=submit]");
    var predId = form.dataset.predId || "";
    log.scrollTop = log.scrollHeight;

    function esc(s) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
    function inline(s) { return esc(s).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/(^|[\s(])_(.+?)_([\s).,]|$)/g, "$1<em>$2</em>$3"); }
    function render(text) {            // tiny, safe markdown: **bold**, _italic_, "- " lists, paragraphs
      var html = "", list = false;
      text.split("\n").forEach(function (line) {
        var m = line.match(/^\s*(?:[-•*]|\d+\.)\s+(.*)$/);
        if (m) { if (!list) { html += "<ul>"; list = true; } html += "<li>" + inline(m[1]) + "</li>"; }
        else { if (list) { html += "</ul>"; list = false; } if (line.trim()) html += "<p>" + inline(line) + "</p>"; }
      });
      return html + (list ? "</ul>" : "");
    }
    function sourceLabel(src, reason) {
      if (src === "gemini") return "Answered by Gemini";
      if (src === "offline") return reason === "api_error" ? "Offline knowledge base (Gemini unavailable)" : "Offline knowledge base";
      return "";
    }
    function add(role, text, src, reason) {
      var d = document.createElement("div"); d.className = "msg " + role;
      d.innerHTML = role === "user" ? "<p>" + esc(text) + "</p>" : render(text);
      var label = role === "assistant" ? sourceLabel(src, reason) : "";
      if (label) { var s = document.createElement("span"); s.className = "src"; s.textContent = label; d.appendChild(s); }
      log.appendChild(d); log.scrollTop = log.scrollHeight; return d;
    }
    // render server-side history with the same formatter
    log.querySelectorAll(".msg[data-raw]").forEach(function (el) {
      var raw = el.getAttribute("data-raw");
      el.innerHTML = el.classList.contains("user") ? "<p>" + esc(raw) + "</p>" : render(raw);
    });

    function send(text) {
      text = text.trim(); if (!text) return;
      add("user", text); input.value = ""; sendBtn.disabled = true;
      var wait = add("assistant", "Thinking…"); wait.classList.add("typing");
      fetch("/api/assistant/chat", {
        method: "POST", headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf },
        body: JSON.stringify({ message: text, id: predId || null })
      }).then(function (r) { return r.json().catch(function () { return {}; }); })
        .then(function (d) {
          wait.remove();
          add("assistant", d.response || "Sorry, I could not answer that. Please try again.", d.source, d.reason);
        }).catch(function () {
          wait.remove(); add("assistant", "Network problem: I could not reach the server. Please check that the app is running and try again.");
        }).then(function () { sendBtn.disabled = false; input.focus(); });
    }
    form.addEventListener("submit", function (e) { e.preventDefault(); send(input.value); });
    document.querySelectorAll("[data-ask]").forEach(function (b) { b.addEventListener("click", function () { send(b.dataset.ask); }); });
    var clear = document.getElementById("chat-clear");
    if (clear) clear.addEventListener("click", function () {
      fetch("/api/assistant/clear", { method: "POST", headers: { "X-CSRF-Token": csrf } }).then(function () {
        log.innerHTML = ""; add("assistant", "Chat cleared. How can I help with your farm today?");
      });
    });
  }
})();
