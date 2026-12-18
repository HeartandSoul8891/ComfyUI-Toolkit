// web/wildcard_insert.js
import { app } from "../../scripts/app.js";

const NODE_ID = "CLIPTextEncodePrompt";
const clean = (s) => (typeof s === "string" ? s.trim() : "");
const isNode = (n) => !!n && (clean(n.comfyClass) === NODE_ID || clean(n.type) === NODE_ID);
const isPlaceholder = (v) => {
  const s = clean(v);
  return !s || s.startsWith("---") || s.startsWith("⤵") || s.startsWith("(No");
};
const toToken = (v) =>
  "__" + clean(v).replace(/^\[[^\]]*\]\s*/, "").replace(/\\/g, "/") + "__";

console.log("[WildcardInsert] js loaded");

function textareaOf(w) {
  for (const el of [w?.inputEl, w?.element]) {
    if (!el) continue;
    if (el.tagName === "TEXTAREA") return el;
    const t = el.querySelector?.("textarea");
    if (t) return t;
  }
  return null;
}

function watch(node) {
  let last;
  setInterval(() => {
    if (!node.graph) return;
    const combo = node.widgets?.find((w) => clean(w.name) === "insert_wildcard");
    const textW = node.widgets?.find((w) => clean(w.name) === "text");
    if (!combo || !textW) return;

    if (last === undefined) { last = combo.value; return; }   // ignore restored workflows
    if (combo.value === last) return;
    last = combo.value;
    if (isPlaceholder(last)) return;

    const token = toToken(last);
    const cur = String(textW.value ?? "");
    const next = (cur.length ? cur.replace(/\s*$/, " ") : "") + token;

    textW.value = next;
    const ta = textareaOf(textW);
    if (ta) {
      ta.value = next;
      ta.dispatchEvent(new Event("input", { bubbles: true }));  // repaints your colour overlay
    }
    node.setDirtyCanvas(true, true);
    console.log("[WildcardInsert] inserted", token);

    last = combo.options?.values?.[0] ?? "";   // snap back so the same entry can be re-picked
    combo.value = last;
  }, 150);
}

app.registerExtension({
  name: "Toolkit.CLIPTextEncodePrompt.WildcardInsert",
  nodeCreated(node) {
    if (!isNode(node)) return;
    console.log("[WildcardInsert] watching node", node.id);
    watch(node);
  },
});