import { app } from "../../scripts/app.js";

const NODE_ID  = "CLIPTextEncodePrompt";
const COMBO_ID = "insert_wildcard";
const TEXT_ID  = "text";
const LOG = (...a) => console.log("[WildcardInsert]", ...a);
const clean = (s) => (typeof s === "string" ? s.trim() : "");   // same guard as text_preview.js

const isNode = (n) =>
  !!n && (clean(n.comfyClass) === NODE_ID || clean(n.type) === NODE_ID);

const isPlaceholder = (v) => {
  const s = clean(v);
  return !s || s.startsWith("---") || s.startsWith("(No") || s.startsWith("⤵");
};

// "[SDXL] clothes\top" -> "__clothes/top__"   (backslashes MUST become /)
const toToken = (label) =>
  "__" + clean(label).replace(/^\[[^\]]*\]\s*/, "").replace(/\\/g, "/") + "__";

function findTextarea(widget) {
  for (const el of [widget?.inputEl, widget?.element]) {
    if (!el) continue;
    if (el.tagName === "TEXTAREA") return el;
    const t = el.querySelector?.("textarea");
    if (t) return t;
  }
  return null;
}

function insert(node, textW, label) {
  const token = toToken(label);
  const cur   = String(textW.value ?? "");
  const glue  = cur.length && !/\s$/.test(cur) ? " " : "";
  const next  = cur + glue + token;

  textW.value = next;                       // widget model (what gets saved/queued)
  const ta = findTextarea(textW);
  if (ta) {
    ta.value = next;
    ta.dispatchEvent(new Event("input", { bubbles: true }));  // repaints prompt_syntax overlay
  }
  node.setDirtyCanvas?.(true, true);
  app.graph.setDirtyCanvas(true, true);
  LOG("inserted", token);
}

app.registerExtension({
  name: "Toolkit.CLIPTextEncodePrompt.WildcardInsert",

  nodeCreated(node) {
    if (!isNode(node)) return;

    const combo = node.widgets?.find((w) => clean(w.name) === COMBO_ID);
    const textW = node.widgets?.find((w) => clean(w.name) === TEXT_ID);
    if (!combo || !textW) {
      console.warn("[WildcardInsert] widgets not found:", node.widgets?.map((w) => w.name));
      return;
    }
    LOG("hooked on node", node.id);

    const orig = combo.callback;
    let resetting = false;

    combo.callback = function (value, ...rest) {
      if (!resetting && !isPlaceholder(value)) insert(node, textW, value);

      // snap back to entry 0 so re-picking the same wildcard fires again
      resetting = true;
      combo.value = combo.options?.values?.[0] ?? "";
      resetting = false;

      return orig?.call(this, value, ...rest);
    };
  },
});