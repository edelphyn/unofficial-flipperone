"use strict";
// Headless stand-in for the `slint-ui` Node package, for running FlipCTL script apps in the lab.
// Only what Flipper's `flipctl` module uses. Keys come from FLIPCTL_KEYS; each change on screen
// is printed as text (see ../../README.md). Mirrors python/slint.py.
const SPECIAL = { up: "", down: "", left: "", right: "", ok: "\n",
    back: "\b", escape: "z", close: "z", view: "x", power: "c", edit: "v", run: "b", ptt: "a" };
const state = { quit: false, pages: [], frame: 0, last: null, resolve: [] };

class ArrayModel extends Array {
    constructor(items) { super(); this.push(...items); }
    static get [Symbol.species]() { return Array; }
    rowCount() { return this.length; }
    rowData(i) { return this[i]; }
    setRowData(i, v) { this[i] = v; }
    remove(start, n) { this.splice(start, n); }
}

function text(p) {
    const out = [];
    const mode = p.mode || 0;
    const rows = Array.from(p.rows || []);
    if (mode === 0) {
        out.push("=== frame {n} [rows] ===");
        const off = p.offset || 0;
        for (const r of rows.slice(off, off + 8)) {
            const dim = r.dim ? " (dim)" : "";
            const pct = r.percent || 0;
            if (r.kind === 1) out.push("-".repeat(16));
            else if (r.kind === 2) out.push(`${r.label} [${"#".repeat(Math.floor(pct / 10)).padEnd(10)}] ${r.value || pct + "%"}${dim}`);
            else if (r.kind === 3) out.push(`${r.label}${dim}`);
            else if (r.kind === 4) out.push(`${r.label}  < ${r.value} >`);
            else if (r.kind === 5) out.push(`## ${r.label}  ${r.value}`);
            else out.push(`${r.label} ......... ${r.value}${dim}`);
        }
        if (rows.length > off + 8) out.push(`(more below: ${rows.length - off - 8} rows)`);
    } else if (mode === 1) {
        out.push(`=== frame {n} [log: ${p.log_title || ""}] ===`);
        for (const l of Array.from(p.lines || [])) out.push(String(l));
        out.push(`(${p.total || 0} lines, from ${p.log_offset || 0})`);
    } else {
        out.push("=== frame {n} [menu] ===");
        const items = Array.from(p.items || []);
        const sel = p.selected || 0, top = p.scroll || 0;
        items.slice(top, top + 5).forEach((it, j) => {
            const i = top + j;
            const right = it.chevrons ? `< ${it.value || ""} >` : (it.status || "");
            const tag = it.tag ? ` [${it.tag}]` : "";
            out.push(`${i === sel ? ">" : " "} ${it.label || ""}${tag}  ${right}`.trimEnd());
        });
    }
    out.push(Array.from(p.buttons || []).map((b) => `[${b}]`).join(" "));
    return out.join("\n");
}

function dump() {
    for (const page of state.pages) {
        const t = text(page._props);
        if (t !== state.last) {
            state.last = t;
            state.frame += 1;
            console.log(t.replace("{n}", String(state.frame)));
        }
    }
}

function makePage() {
    const props = { visible_rows: 8 };
    const appKeys = {};
    const page = new Proxy({ _props: props, AppKeys: appKeys }, {
        get(target, k) {
            if (k in target) return target[k];
            if (k === "run") return run;
            if (k === "show" || k === "hide") return () => dump();
            return props[k];
        },
        set(target, k, v) { props[k] = v; return true; },
    });
    state.pages.push(page);
    return page;
}

function press(name) {
    for (const page of state.pages) {
        if (typeof page.AppKeys.key === "function") {
            const t = SPECIAL[name] || name;
            console.log(`>>> key ${name}`);
            page.AppKeys.key(t, true);
            page.AppKeys.key(t, false);
        }
    }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function run() {
    const watcher = setInterval(dump, 20);
    dump();
    (async () => {
        const keys = (process.env.FLIPCTL_KEYS || "").split(",").map((k) => k.trim().toLowerCase()).filter(Boolean);
        await sleep(50);
        for (const k of keys) {
            if (state.quit) return;
            if (k.startsWith("wait:")) { await sleep(parseFloat(k.slice(5)) * 1000); continue; }
            press(k);
            await sleep(100);
            dump();
        }
        const end = Date.now() + parseFloat(process.env.FLIPCTL_RUN_S || "2") * 1000;
        while (!state.quit && Date.now() < end) await sleep(20);
        if (!state.quit) { console.log("--- (still running after the last key; stopped by the lab)"); quitEventLoop(); }
    })();
    return new Promise((resolve) => state.resolve.push(() => { clearInterval(watcher); resolve(); }));
}

function quitEventLoop() {
    if (state.quit) return;
    state.quit = true;
    dump();
    console.log(state.frame ? "--- app closed" : "--- no frames drawn");
    for (const r of state.resolve) r();
    // timers an app left running would keep node alive; the app is closed, so end here
    setTimeout(() => process.exit(0), 50).unref();
}

function loadFile() {
    return { Page: function Page() { return makePage(); } };
}

class Image {}

module.exports = { loadFile, ArrayModel, quitEventLoop, runEventLoop: run, Image };
