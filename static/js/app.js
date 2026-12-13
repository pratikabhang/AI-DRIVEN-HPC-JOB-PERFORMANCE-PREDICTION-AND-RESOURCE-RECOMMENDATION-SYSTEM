// HPC Job Advisor front-end: animations, live cluster status, job monitoring, toasts, theme. No inline scripts (CSP: script-src 'self').
(function () {
  "use strict";
  var doc = document, body = doc.body;
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var $ = function (s, r) { return (r || doc).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || doc).querySelectorAll(s)); };
  var TERMINAL = ["COMPLETED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED", "SUBMIT_FAILED"];

  var box = $(".toasts");
  window.toast = function (msg, kind, ms) {
    if (!box) return;
    var t = doc.createElement("div");
    t.className = "toast " + (kind || "");
    t.textContent = msg;
    box.appendChild(t);
    setTimeout(function () { t.style.opacity = "0"; t.style.transition = "opacity .4s"; setTimeout(function () { t.remove(); }, 450); }, ms || 4500);
  };

  if (!reduce) { body.classList.add("anim"); }
  $$("a[href^='/']").forEach(function (a) {
    a.addEventListener("click", function (e) {
      if (reduce || e.metaKey || e.ctrlKey || e.shiftKey || a.target === "_blank" || a.hasAttribute("download") || a.getAttribute("href").indexOf("/download/") === 0) return;
      e.preventDefault();
      body.classList.add("leaving");
      setTimeout(function () { window.location = a.href; }, 160);
    });
  });

  $$("[data-count]").forEach(function (el) {
    var end = parseFloat(el.getAttribute("data-count")), dec = parseInt(el.getAttribute("data-dec") || "0", 10);
    if (isNaN(end)) return;
    if (reduce) { el.textContent = end.toFixed(dec); return; }
    var t0 = performance.now();
    (function step(now) { var k = Math.min(1, (now - t0) / 900), e = 1 - Math.pow(1 - k, 3); el.textContent = (end * e).toFixed(dec); if (k < 1) requestAnimationFrame(step); })(t0);
  });
  function setBars() { $$(".bar > i[data-pct]").forEach(function (i) { var p = Math.max(0, Math.min(100, parseFloat(i.getAttribute("data-pct")) || 0)); setTimeout(function () { i.style.width = p + "%"; }, 80); }); }
  setBars();

  var tb = $("#theme-toggle");
  function curTheme() { return doc.documentElement.getAttribute("data-theme") || (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"); }
  function paintToggle() { if (tb) tb.textContent = curTheme() === "dark" ? "\u2600 Light" : "\u263E Dark"; }
  paintToggle();
  if (tb) tb.addEventListener("click", function () {
    var n = curTheme() === "dark" ? "light" : "dark";
    doc.documentElement.setAttribute("data-theme", n);
    try { localStorage.setItem("hpcadv-theme", n); } catch (e) { /* ignore */ }
    paintToggle();
  });

  var sel = $("#app-select"), size = $("#size-input"), hint = $("#size-hint");
  function appHint() { if (sel && hint) hint.textContent = sel.options[sel.selectedIndex].getAttribute("data-hint") || ""; }
  if (sel) {
    sel.addEventListener("change", function () {
      var o = sel.options[sel.selectedIndex];
      if (size && o.getAttribute("data-default")) size.value = o.getAttribute("data-default");
      appHint();
    });
    appHint();
  }

  function paintSummary(s) {
    var c1 = $("#chip-slurm"), c2 = $("#chip-nodes");
    if (c1) {
      var on = s.mode === "slurm" && s.controller_up;
      c1.className = "chip status " + (s.mode !== "slurm" ? "warn" : on ? "ok" : "bad");
      c1.innerHTML = '<span class="live ' + (s.mode !== "slurm" ? "warn" : on ? "on" : "off") + '"></span>';
      c1.appendChild(doc.createTextNode(s.mode !== "slurm" ? " SLURM not used (" + s.mode + " mode)" : on ? " SLURM ON \u00b7 controller up" : " SLURM OFF"));
      c1.title = s.message || "";
    }
    if (c2) {
      c2.className = "chip status " + (s.mode !== "slurm" ? "info" : s.all_connected ? "ok" : s.nodes_connected > 0 ? "warn" : "bad");
      c2.textContent = s.mode !== "slurm" ? s.nodes_total + " node(s) configured" : s.nodes_connected + " / " + s.nodes_total + " nodes connected";
      c2.title = s.message || "";
    }
  }
  if ($("#chip-slurm")) { var poll = function () { fetch("/api/cluster/summary").then(function (r) { return r.json(); }).then(paintSummary).catch(function () {}); }; poll(); setInterval(poll, 8000); }

  function paintNode(n) {
    var card = $("[data-node='" + n.name + "']");
    if (!card) return;
    var st = $(".n-state", card); if (st) { st.textContent = n.state; st.className = "chip n-state b-" + n.state; }
    var cs = $(".n-status", card); if (cs) cs.textContent = n.status_text;
    var lv = $(".live", card); if (lv) lv.className = "live " + (n.connected ? "on" : "off");
    var ld = $(".n-load", card); if (ld) ld.textContent = n.cpu_load === null ? "-" : n.cpu_load.toFixed(2);
    var jb = $(".n-jobs", card); if (jb) jb.textContent = n.jobs && n.jobs.length ? "job " + n.jobs.join(", ") : "idle";
    var cpu = $("[data-bar='cpu']", card); if (cpu) cpu.firstElementChild.setAttribute("data-pct", n.cpus ? (100 * n.cpus_alloc / n.cpus) : 0);
    var mem = $("[data-bar='mem']", card); if (mem) mem.firstElementChild.setAttribute("data-pct", n.memory_gb ? (100 * n.mem_alloc_gb / n.memory_gb) : 0);
    setBars();
  }
  if ($("[data-live-cluster]")) setInterval(function () {
    fetch("/api/cluster").then(function (r) { return r.json(); }).then(function (c) {
      (c.nodes || []).forEach(paintNode);
      var b = $("#conn-banner");
      if (b && c.totals) {
        var all = c.totals.nodes_up === c.totals.nodes && c.totals.nodes > 0;
        b.className = "banner " + (c.available ? (all ? "ok" : "warn") : "bad");
        $("#conn-text", b).textContent = !c.available ? "SLURM is not reachable" : all ? "All " + c.totals.nodes + " worker nodes are connected" : c.totals.nodes_up + " of " + c.totals.nodes + " worker nodes are connected";
      }
    }).catch(function () {});
  }, 5000);
  var ct = $("#conn-test");
  if (ct) ct.addEventListener("click", function () {
    ct.disabled = true; ct.textContent = "Testing every node \u2026";
    fetch("/api/cluster/check", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" })
      .then(function (r) { return r.json(); })
      .then(function (j) {
        window.toast((j.ok ? "\u2714 " : "\u2716 ") + j.message + (j.answered && j.answered.length ? " (" + j.answered.join(", ") + ")" : ""), j.ok ? "ok" : "bad", 9000);
        var out = $("#conn-result"); if (out) out.textContent = (j.ok ? "PASS: " : "FAIL: ") + j.message + (j.answered && j.answered.length ? " - answered: " + j.answered.join(", ") : "") + (j.missing && j.missing.length ? " - missing: " + j.missing.join(", ") : "");
      })
      .catch(function () { window.toast("Connectivity test failed to run", "bad"); })
      .then(function () { ct.disabled = false; ct.textContent = "Run connectivity test"; });
  });

  var jobEl = $("[data-refresh-job]");
  if (jobEl) {
    var id = jobEl.getAttribute("data-refresh-job"), last = jobEl.getAttribute("data-sig");
    (function tick() {
      fetch("/api/jobs/" + id + "/refresh", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" })
        .then(function (r) { return r.json(); })
        .then(function (j) {
          var sig = [j.state, j.node_list || "", j.pending_reason || ""].join("|");
          if (TERMINAL.indexOf(j.state) >= 0) { window.toast("Job " + id + " finished: " + j.state, j.state === "COMPLETED" ? "ok" : "bad", 3000); setTimeout(function () { window.location.reload(); }, 900); }
          else if (sig !== last) { window.location.reload(); }
          else { setTimeout(tick, 3000); }
        }).catch(function () { setTimeout(tick, 6000); });
    })();
  }
})();
