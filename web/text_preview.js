import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

const NODE_ID = "TextPreviewToolkit";   // key from NODE_CLASS_MAPPINGS
const WIDGET_ID = "preview_text";

function ensureWidget(node) {
    let w = node.widgets?.find((x) => x.name === WIDGET_ID);
    if (w) return w;

    w = ComfyWidgets["STRING"](node, WIDGET_ID, ["STRING", { multiline: true }], app).widget;
    w.inputEl.readOnly = true;
    w.inputEl.style.opacity = 0.9;
    w.inputEl.style.fontSize = "12px";
    return w;
}

function setText(node, value) {
    const w = ensureWidget(node);
    let text = Array.isArray(value) ? value.join("\n") : value;
    w.value = text == null ? "" : String(text);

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
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_ID) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated?.apply(this, arguments);
            ensureWidget(this);
            this.setSize([340, 200]);
            return r;
        };

        // fired when the backend sends {"ui": {"text": [...]}}
        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (message) {
            onExecuted?.apply(this, arguments);
            setText(this, message?.text);
        };

        // restore the text after reloading a saved workflow
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            const r = onConfigure?.apply(this, arguments);
            const saved = info?.widgets_values ?? this.widgets_values;
            if (saved?.length) setText(this, saved[0]);
            return r;
        };
    },
});