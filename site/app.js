// Progressive enhancement for the ConnectSAM interactive showcase.
// Works cleanly with zero external libraries or network requests.
(function () {
  "use strict";

  var D = window.CONNECTSAM;
  var SVGNS = "http://www.w3.org/2000/svg";

  function $(id) { return document.getElementById(id); }

  function clear(node) { while (node && node.firstChild) node.removeChild(node.firstChild); }

  function el(name, attrs, parent) {
    var node = document.createElementNS(SVGNS, name);
    for (var k in attrs) node.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(node);
    return node;
  }

  function svgText(parent, x, y, str, attrs) {
    var t = el("text", Object.assign({ x: x, y: y }, attrs || {}), parent);
    t.textContent = str;
    return t;
  }

  function fail(where, msg) {
    var box = $(where);
    if (!box) return;
    var p = document.createElement("p");
    p.className = "error";
    p.textContent = msg;
    box.parentNode.insertBefore(p, box);
  }

  if (!D || !D.scenes || !D.segpcbx_table) {
    fail("explorer-panels", "Interactive chart payload failed to load; static benchmark tables below remain complete.");
    return;
  }

  function makeTooltip(box) {
    var tip = document.createElement("div");
    tip.className = "tooltip";
    tip.hidden = true;
    box.style.position = "relative";
    box.appendChild(tip);
    return tip;
  }

  function placeTip(tip, box, x, y, lines) {
    clear(tip);
    lines.forEach(function (l, i) {
      var d = document.createElement("div");
      if (l.swatch) {
        var sw = document.createElement("span");
        sw.className = "swatch " + l.swatch;
        sw.setAttribute("aria-hidden", "true");
        d.appendChild(sw);
      }
      d.appendChild(document.createTextNode(l.text));
      if (i === 0 && !l.swatch) d.style.fontWeight = "600";
      tip.appendChild(d);
    });
    tip.hidden = false;
    var w = tip.offsetWidth;
    var bw = box.clientWidth;
    tip.style.left = Math.max(0, Math.min(bw - w, x + 12)) + "px";
    tip.style.top = Math.max(0, y - tip.offsetHeight - 10) + "px";
  }

  function buildLegend(box, items) {
    var prev = box.previousElementSibling;
    if (prev && prev.classList && prev.classList.contains("legend")) prev.remove();
    var l = document.createElement("div");
    l.className = "legend";
    items.forEach(function (m) {
      var span = document.createElement("span");
      var sw = document.createElement("span");
      sw.className = "swatch " + m.swatch;
      sw.setAttribute("aria-hidden", "true");
      span.appendChild(sw);
      span.appendChild(document.createTextNode(m.name));
      l.appendChild(span);
    });
    box.parentNode.insertBefore(l, box);
  }

  function findSegRow(shots, methodSub) {
    return D.segpcbx_table.find(function (r) {
      return r.shots === shots && r.method.indexOf(methodSub) !== -1;
    }) || null;
  }

  // ---------- 1. Interactive SegPCBX Scene Explorer ----------
  var sceneById = {};
  D.scenes.forEach(function (s) { sceneById[s.id] = s; });

  var sceneSelect = $("scene-select");
  var explorerForm = $("explorer-controls");

  function setImg(id, src, alt) {
    var img = $(id);
    if (!img) return;
    img.src = src;
    img.alt = alt;
  }

  function renderExplorer() {
    var sid = sceneSelect.value;
    var sc = sceneById[sid];
    if (!sc) return;

    var tampRadio = explorerForm.querySelector('input[value="tampered"]');
    var cleanRadio = explorerForm.querySelector('input[value="clean"]');
    if (tampRadio) {
      tampRadio.disabled = !sc.has_tamper;
      if (!sc.has_tamper && tampRadio.checked && cleanRadio) cleanRadio.checked = true;
    }
    var variantEl = explorerForm.querySelector('input[name="variant"]:checked');
    var vname = variantEl ? variantEl.value : "clean";
    if (!sc.variants[vname]) vname = "clean";
    var v = sc.variants[vname];

    var stem = "img/" + sid + "-" + vname;
    var stateTxt = vname === "tampered" ? "tampered CT slice" : "clean CT slice";
    setImg("img-xray", stem + "-xray.png", sc.board_id + " L" + sc.layer + " " + stateTxt);
    setImg("zoom-xray", stem + "-xray-zoom.png", "Magnified " + sc.focus_label + " on " + sc.board_id + " X-ray");
    setImg("img-planes", stem + "-planes.png", sc.board_id + " L" + sc.layer + " 6-class reference showing copper plane");
    setImg("zoom-planes", stem + "-planes-zoom.png", "Magnified 6-class copper-plane crop");
    setImg("img-gt", stem + "-gt.png", sc.board_id + " L" + sc.layer + " 4-class conductor ground truth");
    setImg("zoom-gt", stem + "-gt-zoom.png", "Magnified 4-class conductor ground truth crop");
    setImg("img-otsu", stem + "-otsu.png", "Otsu intensity baseline flooding copper plane on " + sc.board_id);
    setImg("zoom-otsu", stem + "-otsu-zoom.png", "Magnified Otsu flood crop");

    var truthLine = $("truth-line");
    truthLine.textContent = "";
    var desc = sc.board_id + " L" + sc.layer + " (" + v.width + " × " + v.height + " px): " +
      v.gt_nets + " GT conductor nets (" + v.px_trace.toLocaleString() + " trace px, " +
      v.px_pad.toLocaleString() + " pad px, " + v.px_via.toLocaleString() + " via px) beside " +
      v.px_plane.toLocaleString() + " rejected copper-plane px.";
    if (vname === "tampered" && v.tamper_events && v.tamper_events.length) {
      desc += " Injected tampers: " + v.tamper_events.map(function (t) {
        return t.type + " (" + (t.delta_components > 0 ? "+" : "") + t.delta_components + " net delta)";
      }).join(" and ") + ".";
    }
    truthLine.appendChild(document.createTextNode(desc));

    var sam10 = findSegRow(10, "SAM 3 + LoRA (plain, tile=288)");
    var unet10 = findSegRow(10, "U-Net 4-class (plain");
    var tbody = $("scene-decisions");
    clear(tbody);
    var rows = [
      {
        swatch: "swatch-otsu",
        name: "Otsu Threshold (" + sc.board_id + " L" + sc.layer + ")",
        iou: v.otsu_iou.toFixed(3),
        leak: (v.otsu_cp_leak * 100).toFixed(1) + "%",
        status: "Fails (" + (v.otsu_cp_leak * 100).toFixed(0) + "% pour bleed, " + v.otsu_merged + " merged)",
        ok: false
      },
      {
        swatch: "swatch-sam",
        name: "SAM 3 + LoRA K=10 (pcb9 test)",
        iou: sam10.iou_mean.toFixed(3) + " ± " + sam10.iou_std.toFixed(3),
        leak: sam10.cp_leak_pct_mean.toFixed(1) + "%",
        status: "Passes (" + sam10.broken_pct_mean.toFixed(1) + "% broken / " + sam10.merged_pct_mean.toFixed(1) + "% merged)",
        ok: true
      },
      {
        swatch: "swatch-unet",
        name: "U-Net 4-class K=10 (pcb9 test)",
        iou: unet10.iou_mean.toFixed(3) + " ± " + unet10.iou_std.toFixed(3),
        leak: unet10.cp_leak_pct_mean.toFixed(1) + "%",
        status: "Traces collapse (" + unet10.trace_iou.toFixed(3) + " Trace / " + unet10.pad_iou.toFixed(3) + " Pad)",
        ok: false
      }
    ];
    rows.forEach(function (r) {
      var tr = document.createElement("tr");
      var th = document.createElement("th");
      th.scope = "row";
      var sw = document.createElement("span");
      sw.className = "swatch " + r.swatch;
      sw.setAttribute("aria-hidden", "true");
      th.appendChild(sw);
      th.appendChild(document.createTextNode(r.name));
      tr.appendChild(th);
      [r.iou, r.leak].forEach(function (val) {
        var td = document.createElement("td");
        td.className = "num";
        td.textContent = val;
        tr.appendChild(td);
      });
      var tdSt = document.createElement("td");
      tdSt.textContent = r.status;
      tdSt.className = r.ok ? "call-right" : "call-wrong";
      tr.appendChild(tdSt);
      tbody.appendChild(tr);
    });
  }

  explorerForm.addEventListener("change", renderExplorer);
  explorerForm.addEventListener("submit", function (e) { e.preventDefault(); });
  renderExplorer();

  // ---------- 2. Accessible Qualitative Diagnostic Tabs ----------
  var tablist = $("diag-tablist");
  if (tablist) {
    var tabs = Array.prototype.slice.call(tablist.querySelectorAll('[role="tab"]'));
    function selectTab(tab, focusIt) {
      tabs.forEach(function (t) {
        var sel = t === tab;
        t.setAttribute("aria-selected", sel ? "true" : "false");
        t.setAttribute("tabindex", sel ? "0" : "-1");
        var panel = $(t.getAttribute("data-panel"));
        if (panel) panel.hidden = !sel;
      });
      if (focusIt) tab.focus();
    }
    tabs.forEach(function (t, idx) {
      t.addEventListener("click", function () { selectTab(t, false); });
      t.addEventListener("keydown", function (e) {
        var next = null;
        if (e.key === "ArrowRight") next = tabs[(idx + 1) % tabs.length];
        else if (e.key === "ArrowLeft") next = tabs[(idx - 1 + tabs.length) % tabs.length];
        else if (e.key === "Home") next = tabs[0];
        else if (e.key === "End") next = tabs[tabs.length - 1];
        if (next) {
          e.preventDefault();
          selectTab(next, true);
        }
      });
    });
  }

  // ---------- 3. Interactive Shot Scaling Chart ----------
  var shotsArr = [1, 5, 10];
  var metricSelect = $("curve-metric");
  var shotSlider = $("shot-slider");
  var shotOut = $("shot-out");
  var scaleBox = $("scaling-chart");
  var scaleTip = makeTooltip(scaleBox);

  var SCALING_SERIES = [
    { id: "sam_plain", name: "SAM 3 + LoRA (plain, tile=288)", sub: "SAM 3 + LoRA (plain, tile=288)", swatch: "swatch-sam", cls: "series-sam", dot: "dot-sam" },
    { id: "sam_cl", name: "SAM 3 + LoRA (+clDice, tile=288)", sub: "SAM 3 + LoRA (+clDice, tile=288)", swatch: "swatch-cldice", cls: "series-cldice", dot: "dot-cldice" },
    { id: "unet", name: "U-Net 4-class (plain)", sub: "U-Net 4-class (plain", swatch: "swatch-unet", cls: "series-unet", dot: "dot-unet" },
    { id: "prompt", name: "Prompt-only SAM 3 (binary)", sub: "Prompt-only SAM 3", swatch: "swatch-prompt", cls: "series-prompt", dot: "dot-prompt" }
  ];

  function extractMetricVal(row, metric) {
    if (!row) return null;
    if (metric === "fg_iou") return row.iou_mean;
    if (metric === "conn_err") return row.broken_pct_mean + row.merged_pct_mean;
    if (metric === "cp_leak") return row.cp_leak_pct_mean;
    if (metric === "macro_iou") return row.macro_iou;
    return null;
  }

  function renderScaling() {
    var metric = metricSelect.value;
    var activeIdx = +shotSlider.value;
    var activeK = shotsArr[activeIdx];
    shotOut.textContent = "K = " + activeK;
    shotSlider.setAttribute("aria-valuetext", "K = " + activeK + " shots");

    var otsuRow = findSegRow(0, "Otsu Threshold");
    var isPct = metric === "conn_err" || metric === "cp_leak";
    var yMax = isPct ? (metric === "cp_leak" ? 105 : 22) : 1.0;
    if (metric === "cp_leak") yMax = 105;

    var legItems = SCALING_SERIES.filter(function (s) {
      return !(metric === "macro_iou" && s.id === "prompt");
    }).map(function (s) { return { name: s.name, swatch: s.swatch }; });
    if (metric !== "macro_iou") {
      legItems.push({ name: "Otsu K=0 baseline", swatch: "swatch-otsu" });
    }
    buildLegend(scaleBox, legItems);

    var W = Math.max(300, scaleBox.clientWidth);
    var H = Math.round(Math.min(340, Math.max(240, W * 0.45)));
    var m = { l: 52, r: 22, t: 28, b: 40 };
    var iw = W - m.l - m.r;
    var ih = H - m.t - m.b;
    var X = function (i) { return m.l + (i / 2) * iw; };
    var Y = function (v) { return m.t + (1 - Math.min(yMax, Math.max(0, v)) / yMax) * ih; };

    clear(scaleBox);
    scaleBox.appendChild(scaleTip);
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, "aria-hidden": "true" }, scaleBox);

    var ticks = isPct ? (metric === "cp_leak" ? [0, 25, 50, 75, 100] : [0, 5, 10, 15, 20]) : [0, 0.25, 0.5, 0.75, 1.0];
    ticks.forEach(function (v) {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: v === 0 ? "axis" : "grid" }, svg);
      svgText(svg, m.l - 8, Y(v) + 4, isPct ? v + "%" : v.toFixed(2), { "text-anchor": "end" });
    });

    shotsArr.forEach(function (k, idx) {
      el("line", { x1: X(idx), x2: X(idx), y1: m.t, y2: m.t + ih, class: "grid" }, svg);
      svgText(svg, X(idx), H - m.b + 18, "K = " + k + " shots", { "text-anchor": "middle", class: idx === activeIdx ? "label-strong" : "" });
    });

    var yTitle = {
      fg_iou: "Foreground IoU (higher better)",
      conn_err: "Broken + Merged Net Rate % (lower better)",
      cp_leak: "Copper-Plane FP Bleed % (lower better)",
      macro_iou: "4-Class Macro IoU: Trace / Pad / Via (higher better)"
    }[metric];
    svgText(svg, m.l, 15, yTitle, { "text-anchor": "start" });

    // Baseline line for Otsu where applicable
    var otsuVal = extractMetricVal(otsuRow, metric);
    if (otsuVal !== null && metric !== "conn_err") {
      var yo = Y(otsuVal);
      el("line", { x1: m.l, x2: W - m.r, y1: yo, y2: yo, class: "baseline-rule" }, svg);
      svgText(svg, W - m.r, yo - 5, "Otsu K=0 (" + (isPct ? otsuVal.toFixed(1) + "%" : otsuVal.toFixed(3)) + ")", { "text-anchor": "end", fill: "#b91c1c" });
    } else if (metric === "conn_err") {
      svgText(svg, W - m.r, m.t + 12, "Note: Otsu K=0 reaches 100.0% merged nets (off-scale)", { "text-anchor": "end", fill: "#b91c1c" });
    }

    // Active vertical cursor
    el("line", { x1: X(activeIdx), x2: X(activeIdx), y1: m.t, y2: m.t + ih, class: "cursor" }, svg);

    SCALING_SERIES.forEach(function (s) {
      if (metric === "macro_iou" && s.id === "prompt") return;
      var pts = [];
      shotsArr.forEach(function (k, idx) {
        var row = findSegRow(k, s.sub);
        var val = extractMetricVal(row, metric);
        if (val !== null) pts.push({ idx: idx, k: k, val: val, row: row });
      });
      if (!pts.length) return;
      var d = pts.map(function (p, i) { return (i ? "L" : "M") + X(p.idx).toFixed(1) + " " + Y(p.val).toFixed(1); }).join("");
      el("path", { d: d, class: s.cls, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
      pts.forEach(function (p) {
        el("circle", { cx: X(p.idx), cy: Y(p.val), r: p.idx === activeIdx ? 6 : 4, class: s.dot }, svg);
      });
    });

    var hit = el("rect", { x: m.l, y: m.t, width: iw, height: ih, class: "hit" }, svg);
    hit.addEventListener("pointermove", function (e) {
      var rect = svg.getBoundingClientRect();
      var px = (e.clientX - rect.left) * W / rect.width;
      var i = Math.max(0, Math.min(2, Math.round((px - m.l) / iw * 2)));
      var kk = shotsArr[i];
      var lines = [{ text: "K = " + kk + " shots (3-seed mean)" }];
      SCALING_SERIES.forEach(function (s) {
        if (metric === "macro_iou" && s.id === "prompt") return;
        var v = extractMetricVal(findSegRow(kk, s.sub), metric);
        if (v !== null) lines.push({ text: s.name + ": " + (isPct ? v.toFixed(1) + "%" : v.toFixed(3)), swatch: s.swatch });
      });
      placeTip(scaleTip, scaleBox, X(i) * rect.width / W, m.t + 24, lines);
    });
    hit.addEventListener("pointerleave", function () { scaleTip.hidden = true; });

    var sPlain = findSegRow(activeK, "SAM 3 + LoRA (plain, tile=288)");
    var sUnet = findSegRow(activeK, "U-Net 4-class (plain");
    var read = $("scaling-readout");
    if (sPlain && sUnet) {
      if (metric === "fg_iou") {
        read.textContent = "Across 12 held-out test layers at K = " + activeK + " shots: SAM 3 + LoRA plain reaches " + sPlain.iou_mean.toFixed(3) +
          " FG IoU (versus " + sUnet.iou_mean.toFixed(3) + " for U-Net and " + otsuRow.iou_mean.toFixed(3) + " for Otsu).";
      } else if (metric === "conn_err") {
        read.textContent = "Across 12 held-out test layers at K = " + activeK + " shots: SAM 3 + LoRA plain holds " + sPlain.broken_pct_mean.toFixed(1) +
          "% broken + " + sPlain.merged_pct_mean.toFixed(1) + "% merged (" + (sPlain.broken_pct_mean + sPlain.merged_pct_mean).toFixed(1) +
          "% total) versus " + (sUnet.broken_pct_mean + sUnet.merged_pct_mean).toFixed(1) + "% for U-Net.";
      } else if (metric === "cp_leak") {
        read.textContent = "Across 12 held-out test layers at K = " + activeK + " shots: SAM 3 + LoRA plain limits copper-plane bleed to " + sPlain.cp_leak_pct_mean.toFixed(1) +
          "% versus " + sUnet.cp_leak_pct_mean.toFixed(1) + "% for U-Net and 100.0% for Otsu.";
      } else {
        read.textContent = "Across 12 held-out test layers at K = " + activeK + " shots: SAM 3 + LoRA Macro IoU reaches " + sPlain.macro_iou.toFixed(3) +
          " (Trace " + sPlain.trace_iou.toFixed(3) + " / Pad " + sPlain.pad_iou.toFixed(3) + " / Via " + sPlain.via_iou.toFixed(3) + ").";
      }
    }
  }

  metricSelect.addEventListener("change", renderScaling);
  shotSlider.addEventListener("input", renderScaling);
  renderScaling();

  // ---------- 4. K=5 Tiling Dumbbell + K=10 Class Bars + Complete Table 1 ----------
  var tilingBox = $("tiling-chart");
  var classBox = $("class-chart");
  var tilingTip = makeTooltip(tilingBox);
  var classTip = makeTooltip(classBox);

  function renderTilingAndClass() {
    var t0 = findSegRow(5, "SAM 3 + LoRA (plain, tile=0)");
    var t288 = findSegRow(5, "SAM 3 + LoRA (plain, tile=288)");
    if (t0 && t288) {
      buildLegend(tilingBox, [
        { name: "tile=0 (Full frame)", swatch: "swatch-unet" },
        { name: "tile=288 (Hann tiled)", swatch: "swatch-sam" }
      ]);
      var rows = [
        { label: "FG IoU ↑", v0: t0.iou_mean * 100, v1: t288.iou_mean * 100, fmt: function (x) { return (x / 100).toFixed(3); } },
        { label: "Macro IoU ↑", v0: t0.macro_iou * 100, v1: t288.macro_iou * 100, fmt: function (x) { return (x / 100).toFixed(3); } },
        { label: "Trace IoU ↑", v0: t0.trace_iou * 100, v1: t288.trace_iou * 100, fmt: function (x) { return (x / 100).toFixed(3); } },
        { label: "Via IoU ↑", v0: t0.via_iou * 100, v1: t288.via_iou * 100, fmt: function (x) { return (x / 100).toFixed(3); } },
        { label: "Pad IoU ↑", v0: t0.pad_iou * 100, v1: t288.pad_iou * 100, fmt: function (x) { return (x / 100).toFixed(3); } },
        { label: "Merged nets ↓", v0: t0.merged_pct_mean, v1: t288.merged_pct_mean, fmt: function (x) { return x.toFixed(1) + "%"; } },
        { label: "CP bleed ↓", v0: t0.cp_leak_pct_mean, v1: t288.cp_leak_pct_mean, fmt: function (x) { return x.toFixed(1) + "%"; } }
      ];
      var W = Math.max(280, tilingBox.clientWidth);
      var rowH = 30;
      var m = { l: 102, r: 22, t: 10, b: 28 };
      var H = m.t + rows.length * rowH + m.b;
      var iw = W - m.l - m.r;
      var X = function (v) { return m.l + (v / 100) * iw; };
      clear(tilingBox);
      tilingBox.appendChild(tilingTip);
      var svg = el("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, "aria-hidden": "true" }, tilingBox);
      [0, 25, 50, 75, 100].forEach(function (v) {
        el("line", { x1: X(v), x2: X(v), y1: m.t, y2: H - m.b, class: v === 0 ? "axis" : "grid" }, svg);
        svgText(svg, X(v), H - 8, v + "%", { "text-anchor": "middle" });
      });
      rows.forEach(function (r, idx) {
        var y = m.t + idx * rowH + rowH / 2;
        var band = el("rect", { x: 0, y: m.t + idx * rowH, width: W, height: rowH, class: "hit" }, svg);
        svgText(svg, m.l - 8, y + 4, r.label, { "text-anchor": "end", class: "label-strong" });
        el("line", { x1: X(r.v0), x2: X(r.v1), y1: y, y2: y, class: "link-line" }, svg);
        el("circle", { cx: X(r.v0), cy: y, r: 5.5, class: "dot-unet" }, svg);
        el("circle", { cx: X(r.v1), cy: y, r: 5.5, class: "dot-sam" }, svg);
        band.addEventListener("pointermove", function (e) {
          var rect = svg.getBoundingClientRect();
          placeTip(tilingTip, tilingBox, (e.clientX - rect.left), y * rect.height / H, [
            { text: r.label },
            { text: "tile=288: " + r.fmt(r.v1), swatch: "swatch-sam" },
            { text: "tile=0: " + r.fmt(r.v0), swatch: "swatch-unet" }
          ]);
        });
        band.addEventListener("pointerleave", function () { tilingTip.hidden = true; });
      });
    }

    var s10 = findSegRow(10, "SAM 3 + LoRA (plain, tile=288)");
    var u10 = findSegRow(10, "U-Net 4-class (plain");
    if (s10 && u10) {
      buildLegend(classBox, [
        { name: "SAM 3 + LoRA K=10 (tile=288)", swatch: "swatch-sam" },
        { name: "U-Net 4-class K=10", swatch: "swatch-unet" }
      ]);
      var clsRows = [
        { label: "Via (6.10% px)", s: s10.via_iou, u: u10.via_iou },
        { label: "Trace (4.76% px)", s: s10.trace_iou, u: u10.trace_iou },
        { label: "Macro FG Avg", s: s10.macro_iou, u: u10.macro_iou },
        { label: "Pad (1.47% px)", s: s10.pad_iou, u: u10.pad_iou }
      ];
      var W2 = Math.max(280, classBox.clientWidth);
      var rowH2 = 44;
      var m2 = { l: 108, r: 48, t: 10, b: 28 };
      var H2 = m2.t + clsRows.length * rowH2 + m2.b;
      var iw2 = W2 - m2.l - m2.r;
      var X2 = function (v) { return m2.l + v * iw2; };
      clear(classBox);
      classBox.appendChild(classTip);
      var svg2 = el("svg", { viewBox: "0 0 " + W2 + " " + H2, width: W2, height: H2, "aria-hidden": "true" }, classBox);
      [0, 0.25, 0.5, 0.75, 1.0].forEach(function (v) {
        el("line", { x1: X2(v), x2: X2(v), y1: m2.t, y2: H2 - m2.b, class: v === 0 ? "axis" : "grid" }, svg2);
        svgText(svg2, X2(v), H2 - 8, v.toFixed(2), { "text-anchor": "middle" });
      });
      clsRows.forEach(function (c, idx) {
        var top = m2.t + idx * rowH2 + 7;
        var band = el("rect", { x: 0, y: m2.t + idx * rowH2, width: W2, height: rowH2, class: "hit" }, svg2);
        svgText(svg2, m2.l - 8, top + 18, c.label, { "text-anchor": "end", class: "label-strong" });
        el("rect", { x: m2.l, y: top, width: Math.max(2, c.s * iw2), height: 12, fill: c.label.indexOf("Pad") === 0 ? "#d97706" : "#1d4ed8", rx: 1.5 }, svg2);
        svgText(svg2, m2.l + c.s * iw2 + 6, top + 10, c.s.toFixed(3), { class: "label-strong" });
        el("rect", { x: m2.l, y: top + 15, width: Math.max(2, c.u * iw2), height: 11, fill: "#ea580c", rx: 1.5 }, svg2);
        svgText(svg2, m2.l + c.u * iw2 + 6, top + 24, c.u.toFixed(3), {});
        band.addEventListener("pointermove", function (e) {
          var rect = svg2.getBoundingClientRect();
          placeTip(classTip, classBox, (e.clientX - rect.left), (top + 10) * rect.height / H2, [
            { text: c.label },
            { text: "SAM 3 + LoRA K=10: " + c.s.toFixed(3), swatch: "swatch-sam" },
            { text: "U-Net 4-class K=10: " + c.u.toFixed(3), swatch: "swatch-unet" }
          ]);
        });
        band.addEventListener("pointerleave", function () { classTip.hidden = true; });
      });
    }
  }

  function populateSegTable() {
    var tb = $("seg-table-body");
    if (!tb) return;
    clear(tb);
    D.segpcbx_table.forEach(function (r) {
      var tr = document.createElement("tr");
      if (r.shots === 10 && r.method.indexOf("SAM 3 + LoRA (plain, tile=288)") !== -1) tr.className = "highlight-row";
      var tdK = document.createElement("td");
      tdK.textContent = "K=" + r.shots;
      tr.appendChild(tdK);
      var th = document.createElement("th");
      th.scope = "row";
      th.textContent = r.method;
      tr.appendChild(th);

      function fmtPm(m, s, pctMode) {
        if (m === null) return "—";
        var suf = pctMode ? "%" : "";
        var d = pctMode ? 1 : 3;
        return r.seeds > 1 ? m.toFixed(d) + suf + " ± " + s.toFixed(d) + suf : m.toFixed(d) + suf;
      }

      [
        fmtPm(r.iou_mean, r.iou_std, false),
        fmtPm(r.broken_pct_mean, r.broken_pct_std, true),
        fmtPm(r.merged_pct_mean, r.merged_pct_std, true),
        fmtPm(r.cp_leak_pct_mean, r.cp_leak_pct_std, true),
        r.trace_iou !== null ? r.trace_iou.toFixed(3) : "—",
        r.pad_iou !== null ? r.pad_iou.toFixed(3) : "—",
        r.via_iou !== null ? r.via_iou.toFixed(3) : "—",
        r.macro_iou !== null ? r.macro_iou.toFixed(3) : "—"
      ].forEach(function (txt) {
        var td = document.createElement("td");
        td.textContent = txt;
        tr.appendChild(td);
      });
      tb.appendChild(tr);
    });
  }

  renderTilingAndClass();
  populateSegTable();

  // ---------- 5. RQ3 Multi-Layer Graph Tamper Chart & Table ----------
  var repairCheck = $("show-repair");
  var tamperBox = $("tamper-chart");
  var tamperTip = makeTooltip(tamperBox);

  function renderTamper() {
    var showRep = repairCheck && repairCheck.checked;
    var rows = D.segpcbx_tamper.filter(function (r) { return showRep || !r.is_repair; });
    buildLegend(tamperBox, [
      { name: "Bridge F1 (12 test bridges)", swatch: "swatch-sam" },
      { name: "Cut F1 (6 test cuts)", swatch: "swatch-unet" },
      { name: "Overall F1", swatch: "swatch-oracle" }
    ]);

    var W = Math.max(300, tamperBox.clientWidth);
    var narrow = W < 560;
    var labelW = narrow ? 0 : 215;
    var rowH = narrow ? 44 : 28;
    var m = { l: labelW + 10, r: 28, t: 10, b: 30 };
    var H = m.t + rows.length * rowH + m.b;
    var iw = W - m.l - m.r;
    var X = function (v) { return m.l + v * iw; };

    clear(tamperBox);
    tamperBox.appendChild(tamperTip);
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, "aria-hidden": "true" }, tamperBox);
    [0, 0.25, 0.5, 0.75, 1.0].forEach(function (v) {
      el("line", { x1: X(v), x2: X(v), y1: m.t, y2: H - m.b, class: v === 0 ? "axis" : "grid" }, svg);
      svgText(svg, X(v), H - 8, v.toFixed(2), { "text-anchor": "middle" });
    });

    rows.forEach(function (r, idx) {
      var y = m.t + idx * rowH + (narrow ? 28 : rowH / 2);
      var band = el("rect", { x: 0, y: m.t + idx * rowH, width: W, height: rowH, class: "hit" }, svg);
      var lblTxt = r.label + " (" + r.clean_fa_boards + "/" + r.clean_boards_total + " FA)";
      if (narrow) svgText(svg, m.l, y - 13, lblTxt, { class: "label-strong" });
      else svgText(svg, labelW, y + 4, lblTxt, { "text-anchor": "end", class: "label-strong" });

      var lo = Math.min(r.cut.F1, r.bridge.F1, r.overall.F1);
      var hi = Math.max(r.cut.F1, r.bridge.F1, r.overall.F1);
      el("line", { x1: X(lo), x2: X(hi), y1: y, y2: y, class: "link-line" }, svg);
      el("circle", { cx: X(r.bridge.F1), cy: y, r: 5.5, class: "dot-sam" }, svg);
      el("circle", { cx: X(r.cut.F1), cy: y, r: 5.5, class: "dot-unet" }, svg);
      el("circle", { cx: X(r.overall.F1), cy: y, r: 4.5, class: "dot-oracle" }, svg);

      band.addEventListener("pointermove", function (e) {
        var rect = svg.getBoundingClientRect();
        placeTip(tamperTip, tamperBox, (e.clientX - rect.left), y * rect.height / H, [
          { text: r.label + " | Clean FA: " + r.clean_fa_boards + "/" + r.clean_boards_total },
          { text: "Bridge F1: " + r.bridge.F1.toFixed(3) + " (TP=" + r.bridge.TP + " FP=" + r.bridge.FP + " FN=" + r.bridge.FN + ")", swatch: "swatch-sam" },
          { text: "Cut F1: " + r.cut.F1.toFixed(3) + " (TP=" + r.cut.TP + " FP=" + r.cut.FP + " FN=" + r.cut.FN + ")", swatch: "swatch-unet" },
          { text: "Overall F1: " + r.overall.F1.toFixed(3) + " | Anchors: " + r.anchors, swatch: "swatch-oracle" }
        ]);
      });
      band.addEventListener("pointerleave", function () { tamperTip.hidden = true; });
    });

    var tb = $("tamper-table-body");
    if (tb) {
      clear(tb);
      rows.forEach(function (r) {
        var tr = document.createElement("tr");
        if (r.label.indexOf("Oracle") === 0) tr.className = "highlight-row";
        var th = document.createElement("th");
        th.scope = "row";
        th.textContent = r.label;
        tr.appendChild(th);
        [
          r.clean_fa_boards + "/" + r.clean_boards_total,
          r.anchors.toFixed(1),
          r.bridge.P.toFixed(3) + " / " + r.bridge.R.toFixed(3) + " / " + r.bridge.F1.toFixed(3),
          r.cut.P.toFixed(3) + " / " + r.cut.R.toFixed(3) + " / " + r.cut.F1.toFixed(3),
          r.overall.P.toFixed(3) + " / " + r.overall.R.toFixed(3) + " / " + r.overall.F1.toFixed(3)
        ].forEach(function (txt) {
          var td = document.createElement("td");
          td.textContent = txt;
          tr.appendChild(td);
        });
        tb.appendChild(tr);
      });
    }
  }

  if (repairCheck) repairCheck.addEventListener("change", renderTamper);
  renderTamper();

  // ---------- 6. Cross-Board Synthetic Chart (data_v2) ----------
  var synthBox = $("synth-chart");
  var synthTip = makeTooltip(synthBox);

  function renderSynth() {
    var seg = D.synthetic_v2.segmentation;
    var points = [
      { label: "Otsu (K=0)", iou: 0.374, brk: 0.0, merged: 12.2, swatch: "swatch-otsu", cls: "dot-oracle" },
      { label: "Prompt SAM 3 (K=10)", iou: seg.sam3_prompt_only.runs.K10_prompt_only.iou_mean, brk: seg.sam3_prompt_only.runs.K10_prompt_only.broken_pct_mean, merged: seg.sam3_prompt_only.runs.K10_prompt_only.merged_pct_mean, swatch: "swatch-prompt", cls: "dot-prompt" },
      { label: "U-Net BCE+Dice (K=1)", iou: seg.unet_baseline.runs.K1_bce_dice.iou_mean, brk: seg.unet_baseline.runs.K1_bce_dice.broken_pct_mean, merged: 0.0, swatch: "swatch-unet", cls: "dot-unet" },
      { label: "U-Net BCE+Dice (K=10)", iou: seg.unet_baseline.runs.K10_bce_dice.iou_mean, brk: seg.unet_baseline.runs.K10_bce_dice.broken_pct_mean, merged: 0.0, swatch: "swatch-unet", cls: "dot-unet" },
      { label: "SAM 3 LoRA v1 Full-Board (K=10)", iou: seg.sam3_lora_v1_fullboard.runs.K10_lora_plain.iou_mean, brk: seg.sam3_lora_v1_fullboard.runs.K10_lora_plain.broken_pct_mean, merged: 0.0, swatch: "swatch-oracle", cls: "dot-oracle" },
      { label: "ConnectSAM v2.1 Plain (K=1)", iou: seg.sam3_lora_v2_tiled_calib.runs.K1_lora_plain.iou_mean, brk: seg.sam3_lora_v2_tiled_calib.runs.K1_lora_plain.broken_pct_mean, merged: 0.16, swatch: "swatch-sam", cls: "dot-sam" },
      { label: "ConnectSAM v2.1 +clDice (K=5)", iou: seg.sam3_lora_v2_tiled_calib.runs.K5_lora_cldice.iou_mean, brk: seg.sam3_lora_v2_tiled_calib.runs.K5_lora_cldice.broken_pct_mean, merged: 0.0, swatch: "swatch-cldice", cls: "dot-cldice" },
      { label: "ConnectSAM v2.1 Plain (K=10)", iou: seg.sam3_lora_v2_tiled_calib.runs.K10_lora_plain.iou_mean, brk: seg.sam3_lora_v2_tiled_calib.runs.K10_lora_plain.broken_pct_mean, merged: 0.0, swatch: "swatch-sam", cls: "dot-sam" }
    ];

    buildLegend(synthBox, [
      { name: "ConnectSAM v2.1 (288x288 Tiled + Calib)", swatch: "swatch-sam" },
      { name: "ConnectSAM v2.1 (+clDice)", swatch: "swatch-cldice" },
      { name: "Few-Shot U-Net (5 seeds)", swatch: "swatch-unet" },
      { name: "Prompt-only SAM 3", swatch: "swatch-prompt" }
    ]);

    var W = Math.max(300, synthBox.clientWidth);
    var H = Math.round(Math.min(320, Math.max(240, W * 0.44)));
    var m = { l: 50, r: 22, t: 26, b: 40 };
    var iw = W - m.l - m.r;
    var ih = H - m.t - m.b;
    var x0 = 0.25, x1 = 1.0, y1 = 12.0;
    var X = function (v) { return m.l + ((v - x0) / (x1 - x0)) * iw; };
    var Y = function (v) { return m.t + (1 - v / y1) * ih; };

    clear(synthBox);
    synthBox.appendChild(synthTip);
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, "aria-hidden": "true" }, synthBox);

    // Target corner zone
    el("rect", { x: X(0.86), y: Y(1.8), width: X(1.0) - X(0.86), height: Y(0) - Y(1.8), fill: "#ecfdf5" }, svg);
    svgText(svg, X(0.93), Y(2.2), "Zero-break target zone", { "text-anchor": "middle", fill: "#15803d" });

    [0, 3, 6, 9, 12].forEach(function (v) {
      el("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: v === 0 ? "axis" : "grid" }, svg);
      svgText(svg, m.l - 8, Y(v) + 4, v + "%", { "text-anchor": "end" });
    });
    [0.25, 0.40, 0.55, 0.70, 0.85, 1.0].forEach(function (v) {
      el("line", { x1: X(v), x2: X(v), y1: m.t, y2: m.t + ih, class: "grid" }, svg);
      svgText(svg, X(v), H - m.b + 18, v.toFixed(2), { "text-anchor": "middle" });
    });
    svgText(svg, m.l + iw / 2, H - 4, "Pixel IoU (20 held-out synthetic boards)", { "text-anchor": "middle" });
    svgText(svg, m.l, 14, "Broken nets % (lower better)", { "text-anchor": "start" });

    points.forEach(function (p) {
      var cx = X(p.iou), cy = Y(p.brk);
      var dot = el("circle", { cx: cx, cy: cy, r: 6.5, class: p.cls }, svg);
      dot.addEventListener("pointermove", function (e) {
        var rect = svg.getBoundingClientRect();
        placeTip(synthTip, synthBox, (e.clientX - rect.left), cy * rect.height / H, [
          { text: p.label, swatch: p.swatch },
          { text: "Mean IoU: " + p.iou.toFixed(3) },
          { text: "Broken nets: " + p.brk.toFixed(2) + "% | Merged: " + p.merged.toFixed(2) + "%" }
        ]);
      });
      dot.addEventListener("pointerleave", function () { synthTip.hidden = true; });
    });

    // Label key outliers cleanly without crowding
    svgText(svg, X(0.374) + 9, Y(0) - 8, "Otsu (12.2% merged)", { fill: "#b91c1c" });
    svgText(svg, X(seg.unet_baseline.runs.K1_bce_dice.iou_mean) - 10, Y(seg.unet_baseline.runs.K1_bce_dice.broken_pct_mean) + 4, "U-Net K=1 (0.949 IoU, 10.5% broken)", { "text-anchor": "end", fill: "#b91c1c" });
    svgText(svg, X(0.85), Y(0) - 10, "v2.1 K=10 (0.959 IoU, 0% broken)", { "text-anchor": "end", fill: "#1d4ed8" });
  }

  renderSynth();

  var resizeTimer;
  window.addEventListener("resize", function () {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(function () {
      renderScaling();
      renderTilingAndClass();
      renderTamper();
      renderSynth();
    }, 120);
  });
})();
