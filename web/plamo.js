import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE_ID = "PalealloyPLaMoTranslate";
const RESULT_PROPERTY = "palealloy_plamo_translation";
const states = new Map();
const jobs = new Map();
const terminals = new Map();
let monitor;

export function dependencies(output, id) {
    const selected = {};
    function visit(key) {
        if (selected[key]) return;
        const node = output[key];
        if (!node) throw new Error(`実行対象が見つかりません: ${key}`);
        selected[key] = { class_type: node.class_type, inputs: node.inputs };
        for (const value of Object.values(node.inputs)) {
            if (Array.isArray(value) && value.length === 2 && typeof value[1] === "number" && output[String(value[0])]) visit(String(value[0]));
        }
    }
    visit(String(id));
    return selected;
}

function canonical(value) {
    if (Array.isArray(value)) return value.map(canonical);
    if (value && typeof value === "object") return Object.fromEntries(Object.keys(value).sort().map(key => [key, canonical(value[key])]));
    return value;
}

const signature = value => JSON.stringify(canonical(value));

function normalizeSavedInputs(graph, visited = new Set()) {
    if (!graph || visited.has(graph)) return;
    visited.add(graph);
    for (const node of graph.nodes ?? []) {
        if (node.type !== NODE_ID) continue;
        const values = node.widgets_values;
        // Frontend 1.45 serializes presentation widgets as holes, but restores
        // only serializable widgets. Normalize before its input migration runs.
        if (Array.isArray(values) && (values.length === 6 || values.length === 7)
            && values[3] == null && values[4] == null && typeof values[5] === "string") {
            node.widgets_values = [...values.slice(0, 3), ...values.slice(5)];
        }
    }
    for (const subgraph of graph.definitions?.subgraphs ?? []) normalizeSavedInputs(subgraph, visited);
}

function executionNodes(graph, prefix = "", result = new Map()) {
    for (const node of graph?._nodes ?? []) {
        const id = prefix + node.id;
        result.set(id, node);
        if (node.subgraph) executionNodes(node.subgraph, `${id}:`, result);
    }
    return result;
}

function dependencyStamp(node, seen = new Set()) {
    if (!node || seen.has(node)) return null;
    seen.add(node);
    return [node.id, node.type, (node.widgets ?? []).filter(w => w.serialize !== false && w.options?.serialize !== false).map(w => [w.name, w.value]),
        (node.inputs ?? []).map((input, index) => [input.name, input.link, dependencyStamp(node.getInputNode?.(index), seen)])];
}

function checkChanges() {
    for (const [node, state] of states) {
        const stamp = signature(dependencyStamp(node));
        if (stamp !== state.stamp) {
            state.stamp = stamp;
            state.generation++;
        }
    }
}

async function history(promptId, wait = false) {
    for (let attempt = 0; attempt < (wait ? 20 : 1); attempt++) {
        const response = await api.fetchApi(`/history/${encodeURIComponent(promptId)}`);
        if (!response.ok) throw new Error("実行結果を取得できませんでした。");
        const record = (await response.json())[promptId];
        if (record) return record;
        if (wait) await new Promise(resolve => setTimeout(resolve, 100));
    }
    if (wait) throw new Error("実行結果の履歴が取得できませんでした。Queue履歴を確認してください。");
}

function rememberTerminal(promptId, error = null) {
    terminals.set(promptId, error);
    if (terminals.size > 64) terminals.delete(terminals.keys().next().value);
}

async function showHistory(promptId) {
    const job = jobs.get(promptId);
    const root = app.rootGraph ?? app.graph;
    const nodes = executionNodes(root);
    if (!job && ![...nodes.values()].some(node => states.has(node))) return;
    const record = await history(promptId, true);
    if (!record) return;
    const workflow = record.prompt?.[3]?.extra_pnginfo?.workflow;
    if (job ? job.root !== root : !workflow?.id || workflow.id !== root.id) return;
    const translations = Object.entries(record.outputs ?? {}).filter(([id, output]) =>
        states.has(nodes.get(id)) && Array.isArray(output.translation));
    if (!translations.length) return;
    const current = await app.graphToPrompt(root);
    checkChanges();
    for (const [id, output] of translations) {
        const node = nodes.get(id);
        const state = states.get(node);
        if (!state || !Array.isArray(output.translation)) continue;
        if (job && (job.node !== node || job.id !== id || job.generation !== state.generation)) continue;
        if (state.pending && state.pending !== promptId) continue;
        if (state.lastPrompt && state.lastPrompt !== promptId && state.lastFinished > (record.status?.messages?.find(m => m[0] === "execution_start")?.[1]?.timestamp ?? 0)) continue;
        if (signature(dependencies(current.output, id)) !== signature(dependencies(record.prompt[2], id))) continue;
        state.lastPrompt = promptId;
        state.lastFinished = record.status?.messages?.find(m => m[0] === "execution_start")?.[1]?.timestamp ?? 0;
        state.result.value = output.translation.join("\n");
        node.setDirtyCanvas?.(true, true);
    }
}

function finish(promptId) {
    const job = jobs.get(promptId);
    if (job) {
        const state = states.get(job.node);
        if (state?.pending === promptId) {
            state.pending = null;
            state.button.name = "翻訳";
            state.button.disabled = false;
        }
        jobs.delete(promptId);
    }
}

async function run(node, state) {
    if (state.pending) return;
    checkChanges();
    const root = app.rootGraph ?? app.graph;
    const id = [...executionNodes(root)].find(([, candidate]) => candidate === node)?.[0];
    if (!id) return;
    state.pending = "submitting";
    state.button.name = "翻訳中…";
    state.button.disabled = true;
    const generation = state.generation;
    try {
        const prompt = await app.graphToPrompt(root);
        // Trim the temporary prompt too: unrelated outputs never reach validation.
        const output = dependencies(prompt.output, id);
        const response = await api.queuePrompt(0, { output, workflow: prompt.workflow }, { partialExecutionTargets: [id] });
        if (!response.prompt_id) throw new Error("翻訳のQueue登録に失敗しました。");
        state.pending = response.prompt_id;
        jobs.set(response.prompt_id, { root, node, id, generation });
        if (terminals.has(response.prompt_id)) {
            const error = terminals.get(response.prompt_id);
            if (error) throw new Error(error);
            await showHistory(response.prompt_id);
            finish(response.prompt_id);
            return;
        }
        // Covers a cached/empty execution that finished before the POST returned.
        const record = await history(response.prompt_id);
        if (record) {
            if (record.status?.status_str === "error") throw new Error(record.status.messages?.find(m => m[0] === "execution_error")?.[1]?.exception_message ?? "翻訳に失敗しました。");
            await showHistory(response.prompt_id);
            finish(response.prompt_id);
        }
    } catch (error) {
        if (generation === state.generation) state.result.value = error.message;
        if (state.pending !== "submitting") finish(state.pending);
        state.pending = null;
        state.button.name = "翻訳";
        state.button.disabled = false;
    }
}

app.registerExtension({
    name: "palealloy.PLaMoTranslate",
    beforeConfigureGraph(data) {
        normalizeSavedInputs(data);
    },
    nodeCreated(node) {
        if (node.comfyClass !== NODE_ID) return;
        const result = document.createElement("textarea");
        result.readOnly = true;
        result.placeholder = "翻訳結果";
        result.setAttribute("aria-label", "翻訳結果");
        Object.assign(result.style, { width: "100%", height: "100%", boxSizing: "border-box", resize: "none", color: "var(--input-text)", background: "var(--comfy-input-bg)" });
        const display = node.addDOMWidget("translation_result", "plamo_result", result, { serialize: false });
        display.serialize = false;
        const state = { result, generation: 0, pending: null, stamp: "" };
        const executed = node.onExecuted;
        node.onExecuted = function (output, ...args) {
            const returned = executed?.call(this, output, ...args);
            // ComfyUI routes this callback to the node in the active workflow.
            // Queue controls may already have advanced upstream seeds, so the
            // current prompt is not a reliable comparison for this result.
            // Manual submissions retain their stricter history checks below.
            if (!state.pending && Array.isArray(output?.translation)) {
                state.result.value = output.translation.join("\n");
                this.setDirtyCanvas?.(true, true);
            }
            return returned;
        };
        state.button = node.addWidget("button", "翻訳", null, () => run(node, state), { serialize: false });
        state.button.serialize = false;
        const widgets = node.widgets.filter(w => w !== display && w !== state.button);
        const modelIndex = widgets.findIndex(w => w.name === "model");
        widgets.splice(modelIndex, 0, state.button, display);
        node.widgets = widgets;
        const serialize = node.onSerialize;
        node.onSerialize = function (data, ...args) {
            const result = serialize?.call(this, data, ...args);
            // Workflow tabs serialize and reconstruct nodes. Keep display state
            // in properties, never in the positional input widget values.
            data.properties = { ...data.properties, [RESULT_PROPERTY]: state.result.value };
            const saved = data.widgets_values;
            const count = this.widgets.filter(widget => widget.serialize !== false).length;
            if (Array.isArray(saved) && saved.length > count) {
                data.widgets_values = saved.filter((_, index) => this.widgets[index]?.serialize !== false);
            }
            return result;
        };
        const configure = node.onConfigure;
        node.onConfigure = function (data, ...args) {
            const returned = configure?.call(this, data, ...args);
            const saved = data.properties?.[RESULT_PROPERTY];
            state.result.value = typeof saved === "string" ? saved : "";
            this.setDirtyCanvas?.(true, true);
            return returned;
        };
        states.set(node, state);
        state.stamp = signature(dependencyStamp(node));
        node.setSize([Math.max(node.size[0], 400), Math.max(node.size[1], 400)]);
        const removed = node.onRemoved;
        node.onRemoved = function (...args) {
            states.delete(node);
            if (state.pending) jobs.delete(state.pending);
            if (!states.size) { clearInterval(monitor); monitor = null; }
            return removed?.apply(this, args);
        };
        if (!monitor) monitor = setInterval(checkChanges, 400);
    },
    setup() {
        api.addEventListener("execution_success", async ({ detail }) => {
            if (!states.size && !jobs.has(detail.prompt_id)) return;
            rememberTerminal(detail.prompt_id);
            try { await showHistory(detail.prompt_id); }
            catch (error) {
                const job = jobs.get(detail.prompt_id);
                const state = job && states.get(job.node);
                checkChanges();
                if (state && state.generation === job.generation) state.result.value = error.message;
                console.warn("[PLaMo Translate]", error.message);
            }
            finally { finish(detail.prompt_id); }
        });
        for (const event of ["execution_error", "execution_interrupted"]) {
            api.addEventListener(event, ({ detail }) => {
                const error = detail.exception_message ?? "翻訳が中断されました。";
                rememberTerminal(detail.prompt_id, error);
                const job = jobs.get(detail.prompt_id);
                const state = job && states.get(job.node);
                checkChanges();
                if (state && state.generation === job.generation) state.result.value = error;
                finish(detail.prompt_id);
            });
        }
    },
});
