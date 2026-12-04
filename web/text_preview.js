import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

const NODE_ID = "TextPreviewToolkit";
const WIDGET_ID = "preview_text";
const LOG = (...a) => console.log("[TextPreview]", ...a);
const clean = (s) => (typeof s === "string" ? s.trim() : "");   // survives stray spaces

LOG("js loaded");

const isPreviewNode = (n) =>
    !!n && (clean(n.comfyClass) === NODE_ID || clean(n.type) === NODE_ID);

function ensureWidget(node) {
    let w = node.widgets?.find((x) => x.name === WIDGET_ID);
    if (w) return w;
    const res = ComfyWidgets.STRING(node, WIDGET_ID, ["STRING", { multiline: true }], app);
    w = res?.widget ?? res;
    if (w?.inputEl) {
        w.inputEl.readOnly = true;
        w.inputEl.style.opacity = "0.95";
        w.inputEl.style.fontSize = "12px";
    }
    return w;
}

function setText(node, value) {
    const w = ensureWidget(node);
    if (!w) return;
    let text = Array.isArray(value) ? value.join("\n") : value;
    text = text == null ? "" : String(text);
    w.value = text;
    if (w.inputEl) w.inputEl.value = text;
    requestAnimationFrame(() => {
        const sz = node.computeSize();
        node.setSize([
            Math.max(node.size[0], sz[0], 320),
            Math.max(node.size[1], sz[1], 160),
        ]);
        app.graph.setDirtyCanvas(true, true);
    });
}

app.registerExtension({
    name: "Toolkit.TextPreview",

    nodeCreated(node) {
        if (!isPreviewNode(node)) return;
        ensureWidget(node);
        node.setSize([360, 220]);
    },

    setup() {
        api.addEventListener("executed", ({ detail }) => {
            const out = detail?.output;
            if (!out?.text) return;
            const node = app.graph.getNodeById(detail.display_node ?? detail.node);
            if (!isPreviewNode(node)) return;
            LOG("text received:", out.text);
            setText(node, out.text);
        });
    },

    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (clean(nodeData?.name) !== NODE_ID) return;
        LOG("node definition matched:", nodeData.name);

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            if (message?.text) setText(this, message.text);
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            const r = onConfigure?.apply(this, arguments);
            const saved = info?.widgets_values ?? this.widgets_values;
            if (saved?.length) setText(this, saved[0]);
            return r;
        };
    },
});