import { app } from "../../scripts/app.js";

const NODE_ID = "CLIPTextEncodePrompt";
const STYLE_ID = "cpth-style";

// NOTE: colors only — never bold/italic in the overlay, or glyph widths would
// drift out of alignment with the real textarea's caret.
if (!document.getElementById(STYLE_ID)) {
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = `
.cpth-comment{color:#7f848e}
.cpth-lora{color:#61afef;text-decoration:underline dotted}
.cpth-wild{color:#d19a66;background:rgba(209,154,102,.14);border-radius:3px}
.cpth-sep{color:#d19a66}
.cpth-weight{color:#98c379}
.cpth-pipe{color:#c678dd}
.cpth-brace-d0{color:#56b6c2}.cpth-brace-d1{color:#61afef}.cpth-brace-d2{color:#c678dd}
.cpth-paren-d0{color:#e5c07b}.cpth-paren-d1{color:#d19a66}.cpth-paren-d2{color:#e06c75}
.cpth-square-d0{color:#9ca3af}.cpth-square-d1{color:#6b7280}.cpth-square-d2{color:#4b5563}
.cpth-error{color:#f44747 !important;text-decoration:underline wavy #f44747;background:rgba(244,71,71,.15)}
textarea.cpth-active::selection{background:rgba(97,175,239,.4)}
`;
    document.head.appendChild(style);
}

// 1 comment | 2 lora | 3 wildcard | 4 $$ | 5 :: | 6 weight | 7 pipe | 8 bracket
const TOKEN_RE = /(#[^\n]*)|(<[^<>\n]+>)|(__[A-Za-z0-9][\w./\\\- ]*?__)|(\$\$)|(::)|(:\s*-?\d+(?:\.\d+)?)|(\|)|([(){}\[\]])/g;

const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

function highlight(text) {
    const out = [];
    const stacks = { "(": [], "{": [], "[": [] };
    const depth = { "(": 0, "{": 0, "[": 0 };
    const closer = { ")": "(", "}": "{", "]": "[" };
    const family = { "(": "paren", ")": "paren", "{": "brace", "}": "brace", "[": "square", "]": "square" };
    let last = 0, m;
    TOKEN_RE.lastIndex = 0;
    while ((m = TOKEN_RE.exec(text)) !== null) {
        if (m.index > last) out.push(esc(text.slice(last, m.index)));
        const t = m[0];
        let cls;
        if (m[1]) cls = "cpth-comment";
        else if (m[2]) cls = "cpth-lora";
        else if (m[3]) cls = "cpth-wild";
        else if (m[4] || m[5]) cls = "cpth-sep";
        else if (m[6]) cls = "cpth-weight";
        else if (m[7]) cls = "cpth-pipe";
        else {
            const fam = family[t];
            if (closer[t] === undefined) {                    // opener
                cls = `cpth-${fam}-d${depth[t] % 3}`;
                stacks[t].push(out.length);
                depth[t]++;
            } else {                                          // closer
                const o = closer[t];
                if (depth[o] > 0) { depth[o]--; stacks[o].pop(); cls = `cpth-${fam}-d${depth[o] % 3}`; }
                else cls = "cpth-error";                      // nothing to close!
            }
        }
        out.push(`<span class="${cls}">${esc(t)}</span>`);
        last = m.index + t.length;
    }
    if (last < text.length) out.push(esc(text.slice(last)));
    for (const o of ["(", "{", "["])                          // openers never closed
        for (const idx of stacks[o]) out[idx] = out[idx].replace('class="', 'class="cpth-error ');
    let html = out.join("");
    if (text.endsWith("\n")) html += "\u200b";                // keep last empty line's height
    return html;
}

function findTextarea(widget) {
    if (!widget) return null;
    for (const el of [widget.inputEl, widget.element]) {      // legacy + current frontend
        if (!el) continue;
        if (el.tagName === "TEXTAREA") return el;
        const t = el.querySelector?.("textarea");
        if (t) return t;
    }
    return null;
}

function attach(ta) {
    const parent = ta.parentElement;
    if (!parent) return null;
    if (getComputedStyle(parent).position === "static") parent.style.position = "relative";

    const cs = getComputedStyle(ta);
    const textColor = cs.color;
    let bg = cs.backgroundColor;
    if (!bg || bg === "transparent" || bg === "rgba(0, 0, 0, 0)") bg = "var(--comfy-input-bg, #1e1e1e)";

    const bd = document.createElement("div");
    bd.className = "cpth-backdrop";
    bd.setAttribute("aria-hidden", "true");
    Object.assign(bd.style, {
        position: "absolute", margin: "0", zIndex: "0", pointerEvents: "none", userSelect: "none",
        overflow: "hidden", background: bg, color: textColor,
        fontFamily: cs.fontFamily, fontSize: cs.fontSize, fontWeight: cs.fontWeight,
        fontStyle: cs.fontStyle, lineHeight: cs.lineHeight, letterSpacing: cs.letterSpacing,
        tabSize: cs.tabSize, textAlign: cs.textAlign, textIndent: cs.textIndent,
        whiteSpace: "pre-wrap", overflowWrap: cs.overflowWrap, wordBreak: cs.wordBreak,
        padding: cs.padding, border: `${cs.borderWidth} solid transparent`,
        borderRadius: cs.borderRadius, boxSizing: cs.boxSizing,
    });
    parent.appendChild(bd);

    const prev = { color: ta.style.color, background: ta.style.background,
                   caretColor: ta.style.caretColor, position: ta.style.position, zIndex: ta.style.zIndex };
    Object.assign(ta.style, { color: "transparent", caretColor: textColor,
                              background: "transparent", position: "relative", zIndex: "1" });
    ta.classList.add("cpth-active");

    const layout = () => {
        const pr = parent.getBoundingClientRect(), tr = ta.getBoundingClientRect();
        bd.style.left = `${tr.left - pr.left - parent.clientLeft + parent.scrollLeft}px`;
        bd.style.top = `${tr.top - pr.top - parent.clientTop + parent.scrollTop}px`;
        bd.style.width = `${tr.width}px`;
        bd.style.height = `${tr.height}px`;
    };
    const sync = () => { bd.scrollTop = ta.scrollTop; bd.scrollLeft = ta.scrollLeft; };
    const render = () => { bd.innerHTML = highlight(ta.value); sync(); };

    ta.addEventListener("input", render);
    ta.addEventListener("scroll", sync);
    const ro = new ResizeObserver(() => { layout(); render(); });
    ro.observe(ta);
    layout(); render();

    let lastVal = ta.value;
    return {
        ta,
        poll() { if (ta.value !== lastVal) { lastVal = ta.value; render(); } },  // catches programmatic changes
        detach() {
            ro.disconnect();
            ta.removeEventListener("input", render);
            ta.removeEventListener("scroll", sync);
            bd.remove();
            Object.assign(ta.style, prev);
            ta.classList.remove("cpth-active");
        },
    };
}

function manage(node) {
    const widget = node.widgets?.find((w) => w.name === "text");
    if (!widget) return;
    let state = null;
    const tick = () => {
        if (!node.graph) {                                    // node deleted / workflow switched
            if (state) { state.detach(); state = null; }
            clearInterval(iv);
            return;
        }
        const enabled = node.properties?.cpth_enabled !== false;
        const ta = enabled ? findTextarea(widget) : null;
        if (state && (!ta || ta !== state.ta || !ta.isConnected)) { state.detach(); state = null; }
        if (!state && ta && ta.isConnected) state = attach(ta);
        if (state) state.poll();
    };
    const iv = setInterval(tick, 300);                        // also waits for the DOM widget to mount
    tick();
}

app.registerExtension({
    name: "Toolkit.CLIPTextEncodePrompt.Syntax",
    nodeCreated(node) {                                       // official extension hook
        if (node.comfyClass === NODE_ID) manage(node);
    },
    getNodeMenuItems(node) {
        if (node.comfyClass !== NODE_ID) return [];
        const on = node.properties?.cpth_enabled !== false;
        return [{
            content: on ? "🎨 Disable prompt syntax colors" : "🎨 Enable prompt syntax colors",
            callback: () => {
                node.properties = node.properties || {};
                node.properties.cpth_enabled = !on;           // persisted with the workflow
            },
        }];
    },
});