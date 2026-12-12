/* 一屏三栏的前端逻辑。原生 JS，无构建步骤、无第三方库。
 *
 * 为什么不用 EventSource：对比批次是 POST 提交（SSE 走 POST 是为了患者标识
 * 不进 URL 与访问日志，见 server/app.py 模块说明），EventSource 只支持 GET，
 * 所以这里用 fetch + ReadableStream 自己按 SSE 规范切帧。
 *
 * 无患者身份：页面只消费 SSE 事件里的公开条目字段与展开接口的调用视图，
 * 两者在服务端已按白名单过滤；这里不做、也不能做身份拼装。
 */
(function () {
  "use strict";

  var STREAM_URL = "/api/compare/stream";
  var EXPAND_URL = "/api/items/{item_id}/expand";

  var el = {
    form: document.getElementById("batch-form"),
    input: document.getElementById("batch-input"),
    start: document.getElementById("batch-start"),
    status: document.getElementById("stream-status"),
    itemList: document.getElementById("item-list"),
    itemEmpty: document.getElementById("item-empty"),
    frameNow: document.getElementById("frame-now"),
    framePrior: document.getElementById("frame-prior"),
    frameDetail: document.getElementById("frame-detail"),
    frameRefs: document.getElementById("frame-refs"),
    deltaNote: document.getElementById("delta-note"),
    toolChain: document.getElementById("tool-chain"),
    recomputeItem: document.getElementById("recompute-item"),
    recomputeCallCount: document.getElementById("recompute-call-count"),
    recomputeChain: document.getElementById("recompute-chain"),
    recomputeLatency: document.getElementById("recompute-latency"),
    recomputeFingerprint: document.getElementById("recompute-fingerprint")
  };

  var selectedId = null;
  var items = {};

  // 五值判定 → 标签 class（标签文案取服务端 verdict 原文，不在前端另造一套）
  var VERDICT_CLASS = {
    "明确变化": "verdict-clear",
    "明确回退": "verdict-clear",
    "轻微变化": "verdict-slight",
    "轻微回退": "verdict-slight",
    "无明显变化": "verdict-nochange",
    "无法判定": "verdict-indeterminate"
  };
  var INDETERMINATE = "无法判定";

  function setStatus(text, kind) {
    el.status.textContent = text;
    el.status.className = "status" + (kind ? " is-" + kind : "");
  }

  function text(tag, cls, value) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    node.textContent = value === undefined || value === null ? "—" : String(value);
    return node;
  }

  // 原因码是逗号分隔的一串（服务端写入口径），空串 → 空列表
  function splitCodes(raw) {
    if (!raw) return [];
    return String(raw).split(",").map(function (s) { return s.trim(); })
      .filter(function (s) { return s.length > 0; });
  }

  // ---------------------------------------------------------------- 条目卡片
  function renderItem(item) {
    items[item.item_id] = item;
    var card = document.createElement("li");
    card.className = "item-card";
    card.dataset.itemId = item.item_id;
    if (item.verdict === INDETERMINATE) card.classList.add("is-indeterminate");

    var head = document.createElement("div");
    head.className = "item-head";
    var tag = text("span", "verdict " + (VERDICT_CLASS[item.verdict] || ""), item.verdict || INDETERMINATE);
    head.appendChild(tag);
    head.appendChild(text("span", "item-acc", item.accession_no));
    card.appendChild(head);

    card.appendChild(text("p", "item-summary", item.summary || "（无摘要）"));

    // 判不了定的条目把原因码逐条列出来：医师要看到的是「卡在哪一层」，
    // 而不是一句「无法判定」。服务端给逗号分隔的码，这里原样显示，不另造映射。
    var codes = splitCodes(item.reason_codes);
    if (codes.length) {
      var reasons = document.createElement("ul");
      reasons.className = "reason-list";
      codes.forEach(function (code) {
        var li = document.createElement("li");
        li.className = "reason-code";
        li.textContent = code;
        reasons.appendChild(li);
      });
      card.appendChild(reasons);
      if (item.reason_text) {
        card.appendChild(text("p", "item-reason-text", item.reason_text));
      }
    }
    card.appendChild(
      text("p", "item-meta", "变化像素占比 " + fmt(item.changed_pixel_ratio) +
        " · 判定分值 " + fmt(item.delta_score) + " · 状态 " + (item.status || "—"))
    );

    var open = text("button", "frame-open", "展开依据帧");
    open.type = "button";
    open.addEventListener("click", function (ev) {
      ev.stopPropagation();
      selectItem(item.item_id);
      showFrames(item);
    });
    card.appendChild(open);

    card.addEventListener("click", function () { selectItem(item.item_id); });
    el.itemList.appendChild(card);
    el.itemEmpty.hidden = true;
    if (!selectedId) {
      selectedId = item.item_id;
      showFrames(item);
      loadExpand(item.item_id);
    }
  }

  function renderError(payload) {
    var card = document.createElement("li");
    card.className = "item-card is-error";
    card.appendChild(text("p", "item-summary", "该条未完成：" + (payload.message || "原因未回传")));
    card.appendChild(text("p", "item-meta", "检查号 " + (payload.accession_no || "—") +
      " · 环节 " + (payload.stage || "—")));
    el.itemList.appendChild(card);
    el.itemEmpty.hidden = true;
  }

  function fmt(value) {
    if (value === null || value === undefined || value === "") return "—";
    var num = Number(value);
    return isNaN(num) ? String(value) : num.toFixed(4);
  }

  // ---------------------------------------------------------------- 左栏依据帧
  function fillFrame(figure, uid, label) {
    figure.querySelector(".frame-uid").textContent = uid || "—";
    figure.querySelector(".frame-window").textContent = windowText;
    figure.setAttribute("aria-label", label);
  }

  var windowText = "—";

  function showFrames(item) {
    windowText = fmt(item.window_center) + " / " + fmt(item.window_width);
    fillFrame(el.frameNow, item.now_sop_uid, "本次片依据帧");
    fillFrame(el.framePrior, item.prior_sop_uid, "历史片依据帧");
    el.deltaNote.textContent = "变化像素占比 " + fmt(item.changed_pixel_ratio) +
      "；判定分值 " + fmt(item.delta_score);
  }

  // ---------------------------------------------------------------- 右栏调用链
  function selectItem(itemId) {
    selectedId = itemId;
    var cards = el.itemList.querySelectorAll(".item-card");
    for (var i = 0; i < cards.length; i++) {
      cards[i].classList.toggle("is-selected", cards[i].dataset.itemId === itemId);
    }
    loadExpand(itemId);
  }

  function loadExpand(itemId) {
    fetch(EXPAND_URL.replace("{item_id}", encodeURIComponent(itemId)))
      .then(function (resp) { return resp.json(); })
      .then(function (payload) { renderExpand(payload); })
      .catch(function (err) { renderExpand({ error: String(err) }); });
  }

  function renderExpand(payload) {
    el.toolChain.textContent = "";
    if (payload.error) {
      el.recomputeItem.textContent = payload.error;
      el.recomputeCallCount.textContent = "—";
      el.recomputeChain.textContent = "—";
      el.recomputeLatency.textContent = "—";
      el.recomputeFingerprint.textContent = "—";
      return;
    }
    var binding = payload.binding || {};
    el.recomputeItem.textContent = payload.item_id || "—";
    el.recomputeCallCount.textContent = payload.call_count + "（留痕可查 " + payload.resolved_call_count + "）";
    el.recomputeChain.textContent = payload.chain_available ? "是" : "否（留痕缺失）";
    el.recomputeLatency.textContent = binding.inference_ms ? binding.inference_ms + " ms" : "—";
    el.recomputeFingerprint.textContent = binding.chain_fingerprint || "—";

    var refs = [];
    var calls = payload.tool_calls || [];
    for (var i = 0; i < calls.length; i++) {
      el.toolChain.appendChild(renderCall(calls[i]));
      var uids = calls[i].frame_instance_uids || [];
      for (var j = 0; j < uids.length; j++) {
        if (refs.indexOf(uids[j]) < 0) refs.push(uids[j]);
      }
    }
    el.frameDetail.hidden = refs.length === 0;
    el.frameRefs.textContent = "";
    for (var k = 0; k < refs.length; k++) {
      el.frameRefs.appendChild(text("li", "", refs[k]));
    }
  }

  function renderCall(call) {
    var card = document.createElement("li");
    card.className = "call-card";

    var head = document.createElement("div");
    head.className = "call-head";
    head.appendChild(text("span", "call-name", call.name || "（未命名工具）"));
    head.appendChild(text("span", "call-status", (call.status || "") + " · " +
      (call.duration_ms || 0) + " ms"));
    card.appendChild(head);

    var args = call.args_summary || {};
    var parts = [];
    for (var key in args) {
      if (Object.prototype.hasOwnProperty.call(args, key)) parts.push(key + "=" + args[key]);
    }
    card.appendChild(text("p", "call-args", parts.length ? parts.join("；") : "（无入参）"));

    var probs = call.probabilities || {};
    var probParts = [];
    for (var p in probs) {
      if (Object.prototype.hasOwnProperty.call(probs, p)) probParts.push(p + " " + fmt(probs[p]));
    }
    if (probParts.length) card.appendChild(text("p", "call-probs", probParts.join("；")));

    var uids = call.frame_instance_uids || [];
    if (uids.length) {
      var btn = text("button", "frame-open", "查看依据帧（" + uids.length + "）");
      btn.type = "button";
      var detail = document.createElement("div");
      detail.className = "call-detail";
      detail.hidden = true;
      for (var i = 0; i < uids.length; i++) detail.appendChild(text("div", "", uids[i]));
      btn.addEventListener("click", function () { detail.hidden = !detail.hidden; });
      card.appendChild(btn);
      card.appendChild(detail);
    }
    return card;
  }

  // ---------------------------------------------------------------- SSE 读取
  function parseFrames(buffer) {
    var out = [];
    var chunks = buffer.split("\n\n");
    var rest = chunks.pop();
    for (var i = 0; i < chunks.length; i++) {
      var name = "";
      var data = [];
      var lines = chunks[i].split("\n");
      for (var j = 0; j < lines.length; j++) {
        if (lines[j].indexOf("event:") === 0) name = lines[j].slice(6).trim();
        else if (lines[j].indexOf("data:") === 0) data.push(lines[j].slice(5).trim());
      }
      if (name && data.length) {
        try { out.push({ name: name, data: JSON.parse(data.join("\n")) }); }
        catch (err) { out.push({ name: name, data: { message: String(err) } }); }
      }
    }
    return { events: out, rest: rest };
  }

  function handle(event) {
    if (event.name === "item") renderItem(event.data);
    else if (event.name === "error") renderError(event.data);
    else if (event.name === "done") {
      setStatus("本批完成：成功 " + event.data.emitted + " 条，失败 " + event.data.failed + " 条", "done");
      el.start.disabled = false;
    }
  }

  function startBatch(body) {
    el.itemList.textContent = "";
    el.toolChain.textContent = "";
    selectedId = null;
    el.start.disabled = true;
    setStatus("对比中，逐条到达…");
    fetch(STREAM_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: body
    }).then(function (resp) {
      if (!resp.ok || !resp.body) {
        return resp.json().then(function (j) { throw new Error(j.error || ("HTTP " + resp.status)); });
      }
      var reader = resp.body.getReader();
      var decoder = new TextDecoder("utf-8");
      var buffer = "";
      function pump() {
        return reader.read().then(function (res) {
          if (res.done) return;
          var parsed = parseFrames(buffer + decoder.decode(res.value, { stream: true }));
          buffer = parsed.rest;
          for (var i = 0; i < parsed.events.length; i++) handle(parsed.events[i]);
          return pump();
        });
      }
      return pump();
    }).catch(function (err) {
      setStatus("批次未跑通：" + err.message, "error");
      el.start.disabled = false;
    });
  }

  el.form.addEventListener("submit", function (ev) {
    ev.preventDefault();
    var raw = el.input.value.trim();
    if (!raw) { setStatus("请先填写批次", "error"); return; }
    startBatch(raw);
  });
})();