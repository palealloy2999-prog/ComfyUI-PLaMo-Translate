const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { test } = require("node:test");

// Serialization and migration contracts from the served frontend 1.45.21.
function legacySerialize(node) {
    const data = { type: node.type, widgets_values: [] };
    for (const [index, widget] of node.widgets.entries()) {
        if (widget.serialize !== false) data.widgets_values[index] = widget.value;
    }
    node.onSerialize?.(data);
    return JSON.parse(JSON.stringify(data));
}

function legacyConfigure(node, data) {
    let values = data.widgets_values;
    if (values.length === 7) values = values.filter((_, index) => index !== 4 && index !== 5);
    let index = 0;
    for (const widget of node.widgets) {
        if (widget.serialize === false) continue;
        if (index >= values.length) break;
        widget.value = values[index++];
    }
    node.onConfigure?.(data);
}

async function fixture() {
    const listeners = new Map();
    const records = {};
    const queued = [];
    let extension, monitor;
    const source = { id: 1, type: "PrimitiveStringMultiline", widgets: [{ name: "value", value: "term,translation" }], inputs: [] };
    const node = {
        id: 2, type: "PalealloyPLaMoTranslate", comfyClass: "PalealloyPLaMoTranslate", size: [100, 100],
        inputs: [{ name: "glossary", link: 1 }],
        widgets: ["source_language", "text", "target_language", "model", "device", "keep_alive"].map((name, i) => ({ name, value: ["Auto", "source", "en", "model.gguf", "CUDA", 0][i] })),
        getInputNode() { return source; }, setSize(size) { this.size = size; },
        addDOMWidget(name, type, element, options) { const w = { name, type, element, options }; this.widgets.push(w); return w; },
        addWidget(type, name, value, callback, options) { const w = { name, type, value, callback, options }; this.widgets.push(w); return w; },
    };
    const graph = { id: "workflow-a", _nodes: [source, node] };
    node.graph = graph;
    const output = () => ({
        "1": { class_type: source.type, inputs: { value: source.widgets[0].value } },
        "2": { class_type: node.type, inputs: { text: node.widgets.find(w => w.name === "text").value, glossary: ["1", 0], source_language: "Auto", target_language: "en", model: node.widgets.find(w => w.name === "model").value, device: node.widgets.find(w => w.name === "device").value, keep_alive: node.widgets.find(w => w.name === "keep_alive").value } },
        "3": { class_type: "ImageGeneration", inputs: { prompt: ["2", 1] } },
        "4": { class_type: "OtherOutput", inputs: {} },
    });
    const app = { graph, rootGraph: graph, registerExtension(e) { extension = e; }, async graphToPrompt() { return { output: output(), workflow: { id: graph.id } }; } };
    const api = {
        addEventListener(name, callback) { listeners.set(name, callback); },
        async queuePrompt(number, prompt, options) { queued.push({ number, prompt, options }); return { prompt_id: "job-1" }; },
        async fetchApi(url) { const id = decodeURIComponent(url.split("/").at(-1)); return { ok: true, async json() { return records[id] ? { [id]: records[id] } : {}; } }; },
    };
    const context = vm.createContext({ console, Map, Set, document: { createElement: () => ({ value: "", style: {}, setAttribute() {} }) }, setInterval(callback) { monitor = callback; return 1; }, clearInterval() { monitor = null; }, setTimeout });
    const module = new vm.SourceTextModule(fs.readFileSync(path.join(__dirname, "../web/plamo.js"), "utf8"), { context });
    await module.link(async specifier => {
        const name = specifier.includes("app.js") ? "app" : "api";
        const m = new vm.SyntheticModule([name], function () { this.setExport(name, name === "app" ? app : api); }, { context });
        return m;
    });
    await module.evaluate();
    extension.setup();
    extension.nodeCreated(node);
    const result = node.widgets.find(w => w.name === "translation_result").element;
    const button = node.widgets.find(w => w.type === "button");
    const complete = async (id = "job-1", translation = "translated", promptOutput = output(), timestamp = 100) => {
        records[id] = { prompt: [0, id, promptOutput, { extra_pnginfo: { workflow: { id: graph.id } } }], outputs: { "2": { translation: [translation] } }, status: { status_str: "success", messages: [["execution_start", { timestamp }]] } };
        await listeners.get("execution_success")({ detail: { prompt_id: id } });
    };
    return { node, source, app, api, extension, queued, result, button, complete, output, records, listeners, check: () => monitor?.(), exports: module.namespace };
}

test("manual translation submits only target and upstream; widgets preserve saved order", async () => {
    const f = await fixture();
    assert.deepEqual(f.node.widgets.filter(w => w.serialize !== false).map(w => w.name), ["source_language", "text", "target_language", "model", "device", "keep_alive"]);
    assert.equal(f.result.readOnly, true);
    await f.button.callback();
    assert.equal(f.button.disabled, true);
    await f.button.callback();
    assert.equal(f.queued.length, 1);
    assert.deepEqual(Object.keys(f.queued[0].prompt.output).sort(), ["1", "2"]);
    assert.equal(JSON.stringify(f.queued[0].options.partialExecutionTargets), '["2"]');
    assert.ok(f.output()["3"]);
    await f.complete();
    assert.equal(f.result.value, "translated");
    assert.equal(f.button.disabled, false);
});

test("H3 text and reconstructed result share normal Queue and translation button paths", async () => {
    const f = await fixture();
    const original = '地の文 <b>[english]こんにちは</b> <b>[japanease]こんにちは</b> "秘密"';
    const translated = 'Narrative <b>[english]Hello</b> <b>[japanease]こんにちは</b> "秘密"';
    f.node.widgets.find(w => w.name === "text").value = original;
    f.node.onExecuted({ translation: [translated] });
    assert.equal(f.result.value, translated);
    await f.button.callback();
    assert.equal(f.queued[0].prompt.output["2"].inputs.text, original);
    assert.equal(f.result.value, translated);
    await f.complete("job-1", translated, f.queued[0].prompt.output);
    assert.equal(f.result.value, translated);
});

test("upstream edit preserves previous translation and rejects late result", async () => {
    const f = await fixture();
    await f.complete("previous", "previous translation", f.output(), 50);
    await f.button.callback();
    const submitted = f.queued[0].prompt.output;
    f.source.widgets[0].value = "new => glossary";
    f.check();
    await f.complete("job-1", "stale", submitted);
    assert.equal(f.result.value, "previous translation");
});

test("device selection is submitted and changing it rejects the old result", async () => {
    const f = await fixture();
    await f.complete("previous", "previous translation", f.output(), 50);
    f.node.widgets.find(w => w.name === "keep_alive").value = 30000;
    await f.button.callback();
    assert.equal(f.queued[0].prompt.output["2"].inputs.device, "CUDA");
    assert.equal(f.queued[0].prompt.output["2"].inputs.keep_alive, 30000);
    f.node.widgets.find(w => w.name === "device").value = "CPU";
    f.check();
    await f.complete("job-1", "old GPU result", f.queued[0].prompt.output);
    assert.equal(f.result.value, "previous translation");
});

test("editing text or model preserves translation until the next result arrives", async () => {
    const f = await fixture();
    await f.complete("previous", "previous translation", f.output(), 50);
    for (const [name, value] of [["text", "new source"], ["model", "new-model.gguf"]]) {
        f.node.widgets.find(w => w.name === name).value = value;
        f.check();
        assert.equal(f.result.value, "previous translation");
    }
    await f.button.callback();
    assert.equal(f.result.value, "previous translation");
    assert.equal(f.queued[0].prompt.output["2"].inputs.text, "new source");
    assert.equal(f.queued[0].prompt.output["2"].inputs.model, "new-model.gguf");
    await f.complete("job-1", "updated translation", f.queued[0].prompt.output);
    assert.equal(f.result.value, "updated translation");
});

test("normal Queue updates correct node and ignores older prompt or workflow tab", async () => {
    const f = await fixture();
    await f.complete("normal-2", "new result", f.output(), 200);
    assert.equal(f.result.value, "new result");
    await f.complete("normal-1", "old result", f.output(), 100);
    assert.equal(f.result.value, "new result");
    f.app.rootGraph = { id: "other-workflow", _nodes: [f.node] };
    await f.complete("normal-3", "wrong tab", f.output(), 300);
    assert.equal(f.result.value, "new result");
});

test("success without translation nodes skips history and prompt serialization", async () => {
    const f = await fixture();
    f.node.onRemoved();
    f.app.graph._nodes = [f.source];
    let requests = 0, serializations = 0;
    f.api.fetchApi = async () => { requests++; throw new Error("unexpected history request"); };
    f.app.graphToPrompt = async () => { serializations++; throw new Error("unexpected prompt serialization"); };
    await f.listeners.get("execution_success")({ detail: { prompt_id: "image-only" } });
    assert.equal(requests, 0);
    assert.equal(serializations, 0);
});

test("inactive workflow translation nodes do not trigger history requests", async () => {
    const f = await fixture();
    f.app.rootGraph = { id: "image-workflow", _nodes: [f.source] };
    let requests = 0, serializations = 0;
    f.api.fetchApi = async () => { requests++; throw new Error("unexpected history request"); };
    f.app.graphToPrompt = async () => { serializations++; throw new Error("unexpected prompt serialization"); };
    await f.listeners.get("execution_success")({ detail: { prompt_id: "image-only" } });
    assert.equal(requests, 0);
    assert.equal(serializations, 0);
});

test("history without translation output skips prompt serialization", async () => {
    const f = await fixture();
    let requests = 0;
    f.api.fetchApi = async () => {
        requests++;
        return { ok: true, async json() { return { "image-only": {
            prompt: [0, "image-only", {}, { extra_pnginfo: { workflow: { id: f.app.graph.id } } }],
            outputs: { "3": { images: [] } },
        } }; } };
    };
    let serializations = 0;
    f.app.graphToPrompt = async () => { serializations++; throw new Error("unexpected prompt serialization"); };
    await f.listeners.get("execution_success")({ detail: { prompt_id: "image-only" } });
    assert.equal(requests, 1);
    assert.equal(serializations, 0);
});

test("normal Queue displays executed output immediately after upstream seed advances", async () => {
    const f = await fixture();
    f.source.widgets.push({ name: "seed", value: 256 });
    const submitted = f.output();
    submitted["1"].inputs.seed = 256;
    f.source.widgets.find(w => w.name === "seed").value = 257;
    f.check();
    f.node.onExecuted({ translation: ["updated translation", "second line"] });
    assert.equal(f.result.value, "updated translation\nsecond line");
    // The rest of the workflow can finish later; its history must not erase it.
    await f.complete("normal-seeded", "updated translation\nsecond line", submitted);
    assert.equal(f.result.value, "updated translation\nsecond line");
});

test("executed callback cannot bypass manual submission stale-result checks", async () => {
    const f = await fixture();
    f.result.value = "previous translation";
    await f.button.callback();
    const submitted = f.queued[0].prompt.output;
    f.source.widgets[0].value = "edited input";
    f.check();
    f.node.onExecuted({ translation: ["stale"] });
    await f.complete("job-1", "stale", submitted);
    assert.equal(f.result.value, "previous translation");
});

test("failure is shown without successful output and removal disposes tracking", async () => {
    const f = await fixture();
    await f.button.callback();
    f.listeners.get("execution_error")({ detail: { prompt_id: "job-1", node_id: "2", exception_message: "dependency missing" } });
    assert.equal(f.result.value, "dependency missing");
    assert.equal(f.button.disabled, false);
    f.node.onRemoved();
    f.check();
});

test("failure before Queue POST response releases the manual button", async () => {
    const f = await fixture();
    f.api.queuePrompt = async () => {
        f.listeners.get("execution_error")({ detail: { prompt_id: "fast-error", exception_message: "missing model" } });
        return { prompt_id: "fast-error" };
    };
    await f.button.callback();
    assert.equal(f.result.value, "missing model");
    assert.equal(f.button.disabled, false);
});

test("multiple node displays remain independent", async () => {
    const f = await fixture();
    const second = { ...f.node, id: 5, size: [100, 100], widgets: f.node.widgets.filter(w => w.serialize !== false).map(w => ({ ...w })) };
    f.app.graph._nodes.push(second);
    f.extension.nodeCreated(second);
    const secondResult = second.widgets.find(w => w.name === "translation_result").element;
    secondResult.value = "second node";
    await f.button.callback();
    await f.complete();
    assert.equal(f.result.value, "translated");
    assert.equal(secondResult.value, "second node");
});

test("legacy frontend save and reload preserves all inputs across repeated cycles", async () => {
    let f = await fixture();
    const expected = ["日本語 (ja)", " 前後の空白\n改行あり ", "英語 (en)", "plamo/chosen-model.safetensors", "CPU", 30000];
    f.node.widgets.filter(w => w.serialize !== false).forEach((w, i) => { w.value = expected[i]; });
    f.result.value = "result must not consume a saved slot";
    for (let cycle = 0; cycle < 5; cycle++) {
        const saved = legacySerialize(f.node);
        assert.deepEqual(saved.widgets_values, expected);
        f = await fixture();
        f.extension.beforeConfigureGraph({ nodes: [saved] });
        legacyConfigure(f.node, saved);
        assert.deepEqual(f.node.widgets.filter(w => w.serialize !== false).map(w => w.value), expected);
    }
});

test("previous sparse workflows restore model before frontend input migration", async () => {
    const f = await fixture();
    const saved = { type: f.node.type, widgets_values: ["Auto", "original text", "en", null, null, "plamo/selected.gguf", "CPU"] };
    const other = { type: "OtherNode", widgets_values: [...saved.widgets_values] };
    const data = { nodes: [other], definitions: { subgraphs: [{ nodes: [saved] }] } };
    f.extension.beforeConfigureGraph(data);
    f.extension.beforeConfigureGraph(data);
    legacyConfigure(f.node, saved);
    assert.deepEqual(f.node.widgets.filter(w => w.serialize !== false).map(w => w.value), ["Auto", "original text", "en", "plamo/selected.gguf", "CPU", 0]);
    assert.equal(other.widgets_values.length, 7);
});

test("workflow saved before device input retains model and default CUDA", async () => {
    const f = await fixture();
    const saved = { type: f.node.type, widgets_values: ["Auto", "text", "en", null, null, "plamo/selected.gguf"] };
    f.extension.beforeConfigureGraph({ nodes: [saved] });
    legacyConfigure(f.node, saved);
    assert.equal(f.node.widgets.find(w => w.name === "model").value, "plamo/selected.gguf");
    assert.equal(f.node.widgets.find(w => w.name === "device").value, "CUDA");
    assert.equal(f.node.widgets.find(w => w.name === "keep_alive").value, 0);
});

test("sparse workflow restores keep_alive without moving model or device", async () => {
    const f = await fixture();
    const data = { type: f.node.type, widgets_values: ["Auto", "text", "en", null, null, "model.gguf", "CPU", 60000] };
    f.extension.beforeConfigureGraph({ nodes: [data] });
    legacyConfigure(f.node, data);
    assert.deepEqual(legacySerialize(f.node).widgets_values, ["Auto", "text", "en", "model.gguf", "CPU", 60000]);
});

test("modern compact and named widget values are left unchanged", async () => {
    const f = await fixture();
    const values = ["Auto", "source", "en", "plamo/selected.gguf", "CPU"];
    const data = { widgets_values: [...values], widgets_values_named: { model: "plamo/selected.gguf", device: "CPU" } };
    const expected = JSON.stringify(data);
    f.node.onSerialize(data);
    const { properties, ...inputs } = data;
    assert.equal(JSON.stringify(inputs), expected);
    assert.equal(properties.palealloy_plamo_translation, "");
});

test("translation survives workflow tab reconstruction without consuming input slots", async () => {
    let f = await fixture();
    await f.button.callback();
    await f.complete("job-1", "manual translation\nsecond line");
    const expectedInputs = legacySerialize(f.node).widgets_values;
    for (let cycle = 0; cycle < 3; cycle++) {
        const saved = legacySerialize(f.node);
        assert.deepEqual(saved.widgets_values, expectedInputs);
        f.node.onRemoved();
        f = await fixture();
        f.extension.beforeConfigureGraph({ nodes: [saved] });
        legacyConfigure(f.node, saved);
        assert.equal(f.result.value, "manual translation\nsecond line");
        assert.deepEqual(legacySerialize(f.node).widgets_values, expectedInputs);
    }
    f.node.onExecuted({ translation: ["new Queue result"] });
    const updated = legacySerialize(f.node);
    f.node.onRemoved();
    f = await fixture();
    legacyConfigure(f.node, updated);
    assert.equal(f.result.value, "new Queue result");
});

test("same node IDs in different workflows retain independent translations", async () => {
    const f = await fixture();
    f.node.onExecuted({ translation: ["workflow A"] });
    const savedA = legacySerialize(f.node);
    f.node.onExecuted({ translation: ["workflow B"] });
    const savedB = legacySerialize(f.node);
    legacyConfigure(f.node, savedA);
    assert.equal(f.result.value, "workflow A");
    legacyConfigure(f.node, savedB);
    assert.equal(f.result.value, "workflow B");
    delete savedA.properties;
    legacyConfigure(f.node, savedA);
    assert.equal(f.result.value, "");
});
