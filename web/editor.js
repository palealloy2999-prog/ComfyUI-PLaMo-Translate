import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const SAVED_INPUTS = ["file_path", "encoding", "filename", "text"];

app.registerExtension({
    name: "palealloy.PLaMoGlossaryEditor",
    nodeCreated(node) {
        if (node.comfyClass !== "PalealloyPLaMoGlossaryEditor") return;
        const widget = name => node.widgets.find(item => item.name === name);
        let removed = false, controller;
        const notify = item => {
            item.callback?.(item.value, app.canvas, node, item);
            node.setDirtyCanvas?.(true, true);
        };
        const operate = async save => {
            if (controller) return;
            controller = new AbortController();
            const snapshot = Object.fromEntries(["file_path", "encoding", "filename", "text"].map(name => [name, widget(name).value]));
            load.disabled = store.disabled = true;
            try {
                const response = await api.fetchApi(`/palealloy/plamo/glossary/${save ? "save" : "read"}`, {
                    method: "POST", headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(snapshot), signal: controller.signal,
                });
                const result = await response.json();
                if (!response.ok) throw new Error(result.error ?? "用語集の操作に失敗しました。");
                if (removed) return;
                if (save) {
                    widget("file_path").options.values = ["", ...result.files];
                    if (widget("filename").value === snapshot.filename) {
                        widget("filename").value = result.filename;
                        notify(widget("filename"));
                    }
                } else if (["text", "file_path", "encoding", "filename"].every(name => widget(name).value === snapshot[name])) {
                    widget("text").value = result.text;
                    widget("filename").value = snapshot.file_path;
                    notify(widget("text"));
                    notify(widget("filename"));
                }
            } catch (error) {
                if (!removed && error.name !== "AbortError") window.alert(error.message);
            } finally {
                controller = null;
                load.disabled = store.disabled = false;
            }
        };
        const load = node.addWidget("button", "読み込み", null, () => operate(false), { serialize: false });
        const store = node.addWidget("button", "保存", null, () => operate(true), { serialize: false });
        load.serialize = store.serialize = false;
        node.widgets = [widget("file_path"), widget("encoding"), load, widget("text"), widget("filename"), store];
        const serialize = node.onSerialize;
        node.onSerialize = function (data, ...args) {
            const result = serialize?.call(this, data, ...args);
            // Display order differs from the original saved input order.
            data.widgets_values = SAVED_INPUTS.map(name => widget(name).value);
            return result;
        };
        const configure = node.onConfigure;
        node.onConfigure = function (data, ...args) {
            const result = configure?.call(this, data, ...args);
            const values = data.widgets_values;
            SAVED_INPUTS.forEach((name, index) => {
                if (Array.isArray(values) && index < values.length) widget(name).value = values[index];
                else if (values && !Array.isArray(values) && Object.hasOwn(values, name)) widget(name).value = values[name];
            });
            return result;
        };
        const dispose = node.onRemoved;
        node.onRemoved = function (...args) {
            removed = true;
            controller?.abort();
            return dispose?.apply(this, args);
        };
    },
});
