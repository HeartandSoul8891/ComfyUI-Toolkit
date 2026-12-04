import { app } from "../../scripts/app.js";

const TYPE = "TextPreviewToolkit";

function attach(node) {
  if (node.__tpw) return node.__tpw;
  const el = document.createElement("textarea");
  el.readOnly = true;
  el.spellcheck = false;
  el.style.cssText =
    "box-sizing:border-box;width:100%;height:100%;min-height:120px;resize:none;" +
    "background:var(--comfy-input-bg,#1e1e1e);color:var(--input-text,#e0e0e0);" +
    "border:1px solid var(--border-color,#3a3a3a);border-radius:6px;padding:8px;" +
    "font:12px/1.45 ui-monospace,Consolas,monospace;white-space:pre-wrap;";
  let w;
  if (typeof node.addDOMWidget === "function") {
    w = node.addDOMWidget("preview", "customtext", el, {
      getValue: () => el.value,
      setValue: (v) => { el.value = v == null ? "" : String(v); },
      getMinHeight: () => 140,
    });
  } else {
    w = node.addWidget("customtext", "preview", "", () => {});
  }
  node.__tpw = { el, w };
  node.setSize([Math.max(node.size[0], 340), Math.max(node.size[1], 220)]);
  return node.__tpw;
}

function show(node, text) {
  const { el, w } = attach(node);
  const s = Array.isArray(text) ? text.join("\n") : (text == null ? "" : String(text));
  el.value = s;
  if (w) w.value = s;
  node.setDirtyCanvas(true, true);
}

app.registerExtension({
  name: "Toolkit.TextPreview",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== TYPE) return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      attach(this);
      return r;
    };
    const executed = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      const r = executed?.apply(this, arguments);
      show(this, message?.text);
      return r;
    };
  },
});