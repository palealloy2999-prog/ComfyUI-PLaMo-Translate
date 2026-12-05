const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { test } = require("node:test");

async function fixture() {
    let extension;
    let respond = async () => ({ ok: true, async json() { return { text: "入力,from disk" }; } });
    const requests = [], alerts = [];
    const node = {
        comfyClass: "PalealloyPLaMoGlossaryEditor",
        widgets: ["file_path", "encoding", "filename", "text"].map((name, index) => ({ name, value: ["existing.csv", "Auto", "glossary.csv", "入力,unsaved"][index], options: { values: ["", "existing.csv"] } })),
        addWidget(type, name, value, callback, options) { const item = { type, name, value, callback, options }; this.widgets.push(item); return item; },
        setDirtyCanvas() {},
    };
    const app = { registerExtension(value) { extension = value; } };
    const api = { async fetchApi(url, options) { requests.push({ url, options }); return respond(options); } };
    const context = vm.createContext({ AbortController, window: { alert(value) { alerts.push(value); } } });
    const module = new vm.SourceTextModule(fs.readFileSync(path.join(__dirname, "../web/editor.js"), "utf8"), { context });
    await module.link(async specifier => {
        const name = specifier.includes("app.js") ? "app" : "api";
        return new vm.SyntheticModule([name], function () { this.setExport(name, name === "app" ? app : api); }, { context });
    });
    await module.evaluate();
    extension.nodeCreated(node);
    const widget = name => node.widgets.find(item => item.name === name);
    const serialize = () => {
        const data = { widgets_values: node.widgets.map(item => item.serialize === false ? null : item.value) };
        node.onSerialize(data);
        return JSON.parse(JSON.stringify(data));
    };
    return { node, widget, requests, alerts, serialize, respond(value) { respond = value; } };
}

test("selection alone does not read; load updates the editor and filename", async () => {
    const f = await fixture();
    assert.equal(f.requests.length, 0);
    f.widget("file_path").value = "other.txt";
    assert.equal(f.widget("text").value, "入力,unsaved");
    await f.widget("読み込み").callback();
    assert.equal(f.requests[0].url, "/palealloy/plamo/glossary/read");
    assert.equal(f.widget("text").value, "入力,from disk");
    assert.equal(f.widget("filename").value, "other.txt");
});

test("save sends unsaved editor contents and preserves them in the workflow", async () => {
    const f = await fixture();
    f.widget("text").value = "入力,one,two,three,four,five,six,";
    f.widget("filename").value = "new";
    f.respond(async () => ({ ok: true, async json() { return { filename: "new.csv", files: ["existing.csv", "new.csv"] }; } }));
    await f.widget("保存").callback();
    const body = JSON.parse(f.requests[0].options.body);
    assert.equal(body.text, f.widget("text").value);
    assert.equal(body.filename, "new");
    assert.equal(f.widget("filename").value, "new.csv");
    assert.equal(JSON.stringify(f.widget("file_path").options.values), '["","existing.csv","new.csv"]');
    const saved = f.serialize();
    assert.deepEqual(saved.widgets_values, ["existing.csv", "Auto", "new.csv", body.text]);
    const restored = await fixture();
    restored.node.onConfigure(saved);
    assert.deepEqual(restored.serialize(), saved);
    assert.equal(restored.requests.length, 0);
});

test("display follows load-edit-save order while saved inputs keep their original order", async () => {
    const f = await fixture();
    assert.deepEqual(Array.from(f.node.widgets, item => item.name), ["file_path", "encoding", "読み込み", "text", "filename", "保存"]);
    assert.deepEqual(f.serialize().widgets_values, ["existing.csv", "Auto", "glossary.csv", "入力,unsaved"]);
});

test("old and new workflows reconstruct repeatedly without swapping text and filename", async () => {
    for (const values of [
        ["old.csv", "CP932", "saved.txt", "入力,edited", null, null],
        ["new.csv", "UTF-8", "new.txt", "入力,one,two,"],
    ]) {
        let data = { widgets_values: values };
        for (let cycle = 0; cycle < 3; cycle++) {
            const f = await fixture();
            // The frontend restores serializable widgets in visual order first.
            f.node.widgets.filter(item => item.serialize !== false).forEach((item, index) => { item.value = data.widgets_values[index]; });
            f.node.onConfigure(data);
            assert.equal(f.widget("filename").value, values[2]);
            assert.equal(f.widget("text").value, values[3]);
            data = f.serialize();
            assert.deepEqual(data.widgets_values, values.slice(0, 4));
            assert.equal(f.requests.length, 0);
            f.node.onRemoved();
        }
    }
});

test("a late load does not overwrite edits made while loading", async () => {
    const f = await fixture();
    let finish;
    f.respond(() => new Promise(resolve => { finish = resolve; }));
    const pending = f.widget("読み込み").callback();
    f.widget("text").value = "入力,new unsaved work";
    await f.widget("保存").callback();
    assert.equal(f.requests.length, 1);
    finish({ ok: true, async json() { return { text: "old disk data" }; } });
    await pending;
    assert.equal(f.widget("text").value, "入力,new unsaved work");
    assert.equal(f.widget("読み込み").disabled, false);
});

test("failed save preserves the filename and editing buffer", async () => {
    const f = await fixture();
    f.respond(async () => ({ ok: false, async json() { return { error: "failed" }; } }));
    const before = f.serialize();
    await f.widget("保存").callback();
    assert.deepEqual(f.serialize(), before);
    assert.deepEqual(f.alerts, ["failed"]);
});

test("removing the node aborts pending operations", async () => {
    const f = await fixture();
    f.respond(options => new Promise((_, reject) => {
        options.signal.addEventListener("abort", () => reject(Object.assign(new Error("aborted"), { name: "AbortError" })));
    }));
    const pending = f.widget("読み込み").callback();
    f.node.onRemoved();
    await pending;
    assert.equal(f.requests[0].options.signal.aborted, true);
    assert.equal(f.widget("text").value, "入力,unsaved");
    assert.deepEqual(f.alerts, []);
});
