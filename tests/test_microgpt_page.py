"""Runs the page's complete script in a stand-in browser: train, replay, point, export, open, stop and follow the server."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest

from core.microgpt_wall import LIVE_BRIDGE


HTML = (Path(__file__).resolve().parents[1] / "microgpt_wall.html").read_text(encoding="utf-8")

BROWSER = r"""
const vm = require("node:vm");
const { html, bridge } = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
const scriptOf = text => text.match(/<script>([\s\S]*?)<\/script>/)[1];
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
const event = { preventDefault() {}, stopPropagation() {} };
// Only the canvas methods the page may use exist, so a misspelled one fails here as it does in a browser.
const drawing = [
    "setTransform", "clearRect", "beginPath", "moveTo", "lineTo", "bezierCurveTo", "arc", "rect", "roundRect",
    "clip", "fill", "stroke", "fillRect", "strokeRect", "save", "restore"
];

function openPage(server = null) {
    const errors = [], elements = new Map(), frames = [], files = [];
    let clock = 0;

    class Element {
        constructor(tagName, dataset = {}) {
            const classes = new Set();
            Object.assign(this, {
                tagName, dataset, textContent: "", value: "", hidden: false, disabled: false,
                children: [], listeners: {}, attributes: {}, drawn: null
            });
            this.style = { setProperty() {} };
            this.classList = { toggle: (name, on) => on ? classes.add(name) : classes.delete(name), contains: name => classes.has(name) };
        }
        addEventListener(type, action) { (this.listeners[type] ??= []).push(action); }
        fire(type, details = {}) {
            return Promise.all((this.listeners[type] ?? []).map(action => action({ ...event, target: this, ...details })));
        }
        click() { return this.download ? files.push(this) : this.fire("click"); }
        setAttribute(name, value) { this.attributes[name] = value; }
        getAttribute(name) { return this.attributes[name] ?? null; }
        append(...items) { this.children.push(...items); }
        replaceChildren(...items) { this.children = items; }
        get lastChild() { return this.children.at(-1); }
        matches() { return true; }
        setPointerCapture() {}
        getBoundingClientRect() { return { left: 0, top: 0, width: 900, height: 420 }; }
        // Records what is drawn: every text, the color of every filled cell, and the color of every link.
        getContext() {
            const drawn = this.drawn = { text: [], links: [], cells: {} };
            const context = {
                measureText: value => ({ width: String(value).length * 6 }),
                fillText: (value, x, y) => {
                    if (![x, y].every(Number.isFinite)) throw new Error(`text at ${x}, ${y}`);
                    drawn.text.push(value);
                }
            };
            drawing.forEach(name => { context[name] = (...values) => {
                if (values.flat().some(Number.isNaN)) throw new Error(`${name} got NaN`);
                if (name === "fillRect") drawn.cells[values.slice(0, 2)] = context.fillStyle;
                if (name === "bezierCurveTo") drawn.links.push(null);
                if (name === "stroke" && drawn.links.at(-1) === null) drawn.links[drawn.links.length - 1] = context.strokeStyle;
            }; });
            return context;
        }
    }

    for (const [, tag, rest] of html.matchAll(/<(\w+)([^>]*\bid="[^>]*)>/g)) {
        elements.set(rest.match(/\bid="([^"]+)"/)[1], new Element(tag.toUpperCase()));
    }
    const marked = Object.fromEntries(["source", "stat", "weight-mode"].map(name => [
        `[data-${name}]`,
        [...html.matchAll(new RegExp(`\\sdata-${name}(?:="(\\w+)")?[^>]*>`, "g"))].map(([, mode]) => new Element("SPAN", { weightMode: mode }))
    ]));
    const listeners = {};
    const world = {
        console, structuredClone, Blob, fetch: server,
        innerWidth: 1920, innerHeight: 1080, outerWidth: 1920, outerHeight: 1080, devicePixelRatio: 1,
        addEventListener() {},
        setTimeout: action => setTimeout(action, 2),
        performance: { now: () => clock },
        requestAnimationFrame: action => frames.push(action),
        cancelAnimationFrame: id => { frames[id - 1] = null; },
        matchMedia: () => ({ matches: false }),
        reportError: error => errors.push(error.stack),
        ResizeObserver: class { observe() {} },
        localStorage: { getItem: () => null, setItem() {} },
        getComputedStyle: () => ({ getPropertyValue: name => html.match(new RegExp(`${name}: (#\\w+);`))[1] }),
        URL: { createObjectURL: blob => blob, revokeObjectURL() {} },
        document: {
            documentElement: new Element("HTML"), body: new Element("BODY"),
            addEventListener: (type, action) => { (listeners[type] ??= []).push(action); },
            getElementById: id => elements.get(id) ?? null,
            createElement: tag => {
                const item = new Element(tag.toUpperCase());
                if (tag === "button") elements.set("stop", item);
                return item;
            },
            querySelectorAll: selector => marked[selector],
            querySelector: selector => elements.get(selector) ?? elements.set(selector, new Element("DIV")).get(selector)
        }
    };
    world.window = world.top = vm.createContext(world);

    // The page's functions become properties of its world, so the controls live in an object of their own.
    const page = {
        errors,
        run: code => vm.runInContext(code, world),
        id: id => elements.get(id),
        text: () => Object.fromEntries(page.run("panels").map(id => [id, elements.get(id).drawn.text])),
        badges: () => [...new Set(marked["[data-source]"].map(item => item.textContent))],
        submit: () => Promise.all(listeners.submit.map(action => action(event))),
        // One screen refresh: runs what asked for it and lets 16 ms pass.
        refresh() {
            clock += 16;
            for (let index = 0, count = frames.length; index < count; index++) {
                const action = frames[index];
                frames[index] = null;
                action?.(clock);
            }
        },
        async exported() {
            await elements.get("export").click();
            const link = files.at(-1);
            return { name: link.download, text: await link.href.text() };
        },
        async open(text) {
            await elements.get("snapshot-file").fire("change", { target: { files: [{ name: "x.json", text: async () => text }] } });
            page.refresh();
        }
    };
    page.run(scriptOf(html));
    if (server) page.run(scriptOf(bridge));
    page.refresh();
    return page;
}

// Reads out every cell of every panel, as pointing at it would.
const readOut = `Object.fromEntries(panels.map(id => [id, regionsOf[id].map(region =>
    Array.from({ length: region.rows }, (_, row) => Array.from({ length: region.columns }, (_, column) => region.describe(row, column).join(" | ")))
)]))`;

async function trainAndReplay(page) {
    page.id("name-input").value = "emma";
    await page.id("train-form").fire("submit");
    const visited = [];
    for (let turn = 0, active = true; turn < 5000 && active; turn++) {
        const frame = page.run("player.frame");
        active = page.run("player.playing || loopRequest !== 0");
        if (visited.at(-1) !== frame) { visited.push(frame); page.run(readOut); }
        page.refresh();
    }
    return {
        visited, status: page.id("status").textContent, badges: page.badges(),
        updates: page.id("stat-updates").textContent, loss: page.id("stat-loss").textContent
    };
}

// For each view of the weights: what the readout says, and whether every cell of "letters in" has the color of its value.
function readWeights(page, { before, after, gradient }) {
    const values = {
        weight: (r, c) => after.wte[r][c],
        update: (r, c) => after.wte[r][c] - before.wte[r][c],
        gradient: (r, c) => gradient.wte[r][c]
    };
    const result = Object.fromEntries(Object.entries(values).map(([mode, value]) => {
        page.run(`pickedWeightMode = "${mode}"; paint()`);
        const [area] = page.run("regionsOf.weights"), scale = page.run(`currentTrace().scales["${mode}true"]`);
        const color = page.run("signColor"), { cells } = page.id("weights").drawn;
        const painted = before.wte.every((row, r) => row.every((_, c) =>
            cells[[area.x + c * area.cellW, area.y + r * area.cellH]] === color(value(r, c), scale)
        ));
        return [mode, { painted, cells: page.run(readOut).weights[0] }];
    }));
    page.run("pickedWeightMode = null; paint()");
    return result;
}

// Points at the middle of each panel's last cell, then walks there and back with the keyboard.
async function inspect(page) {
    const result = {};
    for (const id of page.run("panels")) {
        const canvas = page.id(id), said = () => [page.id("tooltip").hidden, page.id("tooltip-value").textContent];
        const [x, y, last, first] = page.run(`(() => {
            const region = regionsOf["${id}"].at(-1), row = region.rows - 1, column = region.columns - 1;
            return [region.x + (column + 0.5) * region.cellW, region.y + (row + 0.5) * region.cellH,
                region.describe(row, column)[0], regionsOf["${id}"][0].describe(0, 0)[0]];
        })()`);
        await canvas.fire("pointermove", { clientX: x, clientY: y });
        const pointed = said();
        await canvas.fire("pointerleave", { pointerType: "mouse" });
        const left = said();
        await canvas.fire("focus");
        for (const key of ["ArrowRight", "ArrowDown", "ArrowLeft", "ArrowUp", "End", "Home"]) await canvas.fire("keydown", { key });
        const home = said();
        await canvas.fire("keydown", { key: "Escape" });
        result[id] = { last, first, pointed, left: left[0], home, closed: said()[0] };
    }
    return result;
}

async function moveAlong(page) {
    const track = page.id("timeline"), frame = () => page.run("player.frame"), visited = [];
    track.children.forEach((block, index) => { block.getBoundingClientRect = () => ({ left: index * 100, width: 90 }); });
    for (const button of [2, 0]) { await track.fire("pointerdown", { button, pointerId: 1, clientX: 245 }); visited.push(frame()); }
    for (const key of ["ArrowRight", "PageUp", "PageDown", "Home", "End"]) { await track.fire("keydown", { key }); visited.push(frame()); }
    await page.id("step-back").click();
    visited.push(frame());
    await page.id("step-forward").click();
    return [...visited, frame()];
}

async function openFile(file, shown) {
    const page = openPage(), looks = () => JSON.stringify([page.text(), page.run(readOut)]);
    await page.open(file.text);
    const result = { name: file.name, same: looks() === shown, status: page.id("status").textContent };
    await page.open(file.text.replace('"loss":', '"los":'));
    result.refusal = page.id("operation-status").textContent;
    result.kept = looks() === shown;
    const { tensors, ...older } = JSON.parse(file.text);
    older.snapshot.surfaces = { lm_head: { weight: [[0.5]], delta: [[0.25]] } };
    await page.open(JSON.stringify(older));
    result.averages = page.run(readOut).weights;
    return [result, page.errors];
}

async function trainManyAndStop(page) {
    const canvas = page.id("weights"), spoken = () => page.id("value-readout").textContent + canvas.getAttribute("aria-label");
    await canvas.fire("focus");
    page.refresh();
    const before = spoken();
    const button = page.id("train-many"), labels = [], running = button.click();
    page.refresh();
    labels.push(button.textContent, spoken() === before);
    await canvas.fire("keydown", { key: "ArrowRight" });
    labels.push(spoken() === before);
    button.click();
    await running.then(() => {}, () => {});
    while (page.run("training")) await pause(5);
    page.refresh();
    return [...labels, button.textContent, page.run("payload.snapshot.step")];
}

// The served page: the same script plus the polling script, against a stand-in server.
async function followServer(record) {
    const posted = [], provenance = { ...record.provenance, source: "python-training" };
    let state = { run: "one", status: "ready", interactive: true, snapshot: null, events: [] };
    const curve = () => Array.from({ length: state.snapshot?.step ?? 0 }, (_, index) => ({ ...record.history[0], step: index + 1 }));
    const update = (step, run = state.run) => {
        state = { ...record, provenance, history: undefined, interactive: false, run, status: "training", snapshot: { ...record.snapshot, step } };
    };
    const reply = (body, ok = true) => ({ ok, json: async () => body });
    const page = openPage(async (path, options = {}) => {
        const { pathname, searchParams } = new URL(path, "http://127.0.0.1");
        if (options.method === "POST") {
            posted.push([pathname, options.body ?? null]);
            if (pathname === "/api/stop") throw new TypeError("Failed to fetch");
            return reply({ error: "enter a non-empty name" }, false);
        }
        if (pathname === "/api/latest") return reply(state);
        return reply({ run: state.run, total: curve().length, entries: curve().slice(searchParams.get("from")) });
    });
    const settle = async done => { for (let turn = 0; turn < 400 && !done(); turn++) { await pause(2); page.refresh(); } };
    const status = () => page.id("status").textContent, shown = () => page.run("[payload.snapshot.step, payload.history.length]");
    const result = {};
    await settle(() => status().includes("WAITING"));
    result.waiting = status();
    page.id("name-input").value = " ";
    await page.submit();
    result.refused = page.id("training-message").textContent;
    update(3);
    await settle(() => shown()[0] === 3);
    result.following = [status(), ...shown()];
    page.run("moveTo(5)");
    update(4);
    await settle(() => status().includes("NOW AT"));
    result.inspecting = [status(), ...shown()];
    page.run("moveTo(Infinity)");
    await settle(() => shown()[0] === 4);
    result.returned = shown();
    update(1, "two");
    await settle(() => shown()[0] === 1);
    result.restarted = shown();
    const hidden = () => ["train-form", "stop"].map(id => page.id(id).hidden);
    state = { ...state, status: "ready", interactive: true };
    await settle(() => !hidden()[0]);
    result.controls = [hidden()];
    await page.id("stop").click();
    await settle(() => status().includes("STOPPED"));
    result.stopped = [status(), posted];
    result.controls.push(hidden());
    return [result, page.errors];
}

(async () => {
    const page = openPage(), result = { start: { status: page.id("status").textContent, badges: page.badges() } };
    result.replay = await trainAndReplay(page);
    result.links = {
        drawn: page.id("signal").drawn.links,
        expected: page.run("signalLinks(currentTrace(), 4).steps.flatMap(step => step.shown.map(link => link.value > 0 ? colors.positive : colors.negative))")
    };
    result.record = JSON.parse(page.run("JSON.stringify(payload)"));
    result.weights = readWeights(page, result.record.tensors);
    result.shown = page.run(readOut);
    result.text = page.text();
    result.numbers = page.run("[1.2345, 12.34, 99.96, 1234.4, 0.1234, 0.001234, 0.0000123, 0, -1.5].map(signed)");
    result.strip = openPage().run('showPayload(trainInBrowser("abcdefghijk")); moveTo(11 * 11 + stageIndex.attention); regionsOf.signal.at(-1).describe(0, 0)[1]');
    const file = await page.exported(), looks = JSON.stringify([result.text, result.shown]);
    result.inspected = await inspect(page);
    for (const key of ["Home", "ArrowDown", "ArrowDown", "ArrowLeft", "ArrowRight"]) await page.id("prediction").fire("keydown", { key });
    result.edge = page.id("tooltip-detail").textContent;
    result.moved = await moveAlong(page);
    result.steady = page.run("[0, 1, 2].map(frame => { moveTo(frame); return regionsOf.signal[2].describe(4, 0)[1]; })");
    result.answered = ["softmax", "loss"].map(step => { page.run(`moveTo(stageIndex.${step})`); return page.run(readOut).prediction[0].flat().filter(text => text.includes("actual")).length; });
    page.run("moveTo(Infinity)");
    await page.id("theme").click();
    result.shortcuts = 0;
    const goBack = { key: "ArrowLeft", altKey: true, preventDefault: () => result.shortcuts++ };
    for (const id of ["signal", "timeline"]) await page.id(id).fire("keydown", goBack);
    const [opened, openErrors] = await openFile(file, looks);
    result.file = opened;
    page.run('payload.events = ["wte", "attention head 0"].map(tensor => ({ kind: "attention_distribution_shift", tensor, step: 1 })); paint()');
    result.event = [page.text().learning.find(text => text.startsWith("Latest")), page.run(readOut).learning[1][0]];
    result.many = await trainManyAndStop(page);
    result.spoken = [];
    for (const name of ["emma", "emma", "é", "é"]) {
        page.id("name-input").value = name;
        await page.id("train-form").fire("submit");
        result.spoken.push(page.id("training-message").textContent);
    }
    const [live, liveErrors] = await followServer(result.record);
    result.live = live;
    page.run('showPayload(trainInBrowser("a")); moveTo(Infinity)');
    result.outside = page.run("panels.filter(id => regionsOf[id].some(area => area.y < 0 || area.y + area.rows * area.cellH > 420))");
    result.errors = [...page.errors, ...openErrors, ...liveErrors];
    process.stdout.write(JSON.stringify(result));
})().catch(error => { process.stderr.write(String(error.stack)); process.exit(1); });
"""


@unittest.skipUnless(shutil.which("node"), "Node.js is required to run the page")
class PageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        done = subprocess.run(
            ["node", "-e", BROWSER], input=json.dumps({"html": HTML, "bridge": LIVE_BRIDGE}),
            text=True, capture_output=True, timeout=60,
        )
        if done.returncode:
            raise AssertionError(done.stderr)
        cls.page = json.loads(done.stdout)

    def test_every_panel_draws_and_answers_in_every_step(self):
        self.assertEqual(self.page["errors"], [])
        self.assertEqual(self.page["replay"]["visited"], list(range(5 * 11 + 4)))

    def test_the_source_of_the_numbers_is_named(self):
        self.assertEqual(self.page["start"], {"status": "SAMPLE DEMO · SYNTHETIC DATA", "badges": ["SYNTHETIC SAMPLE"]})
        replay = self.page["replay"]
        self.assertEqual((replay["status"], replay["badges"]), ("LOCAL MODEL · BROWSER PORT", ["BROWSER MODEL"]))
        self.assertEqual(self.page["file"]["status"], "IMPORTED · LOCAL MODEL · BROWSER PORT")

    def test_weights_are_read_out_and_colored_by_their_value(self):
        tensors = self.page["record"]["tensors"]
        for mode, shown in self.page["weights"].items():
            self.assertTrue(shown["painted"], f"a cell must have the color of the value it names ({mode})")
        for row, column in ((4, 0), (12, 7), (26, 15)):
            before, after, slope = (tensors[key]["wte"][row][column] for key in ("before", "after", "gradient"))
            for mode, values in {"weight": (before, after), "update": (after - before,), "gradient": (slope,)}.items():
                with self.subTest(mode=mode, row=row, column=column):
                    text = self.page["weights"][mode]["cells"][row][column].split(" | ")[0]
                    read = [float(part.replace("−", "-")) for part in re.findall(r"[+−][\d.]+(?:e-\d+)?", text)]
                    self.assertEqual(len(read), len(values), text)
                    for number, value in zip(read, values):
                        self.assertAlmostEqual(number, value, delta=abs(value) * 0.06 + 6e-6)

    def test_numbers_show_three_digits_and_never_invent_one(self):
        self.assertEqual(
            self.page["numbers"], ["+1.23", "+12.3", "+100", "+1234", "+0.123", "+0.00123", "+1.2e-5", "+0", "−1.50"]
        )

    def test_the_other_panels_show_the_recorded_values(self):
        snapshot, shown = self.page["record"]["snapshot"], self.page["shown"]
        self.assertEqual(self.page["replay"]["updates"], "1")
        self.assertEqual(self.page["replay"]["loss"], f"{snapshot['loss']:.2f} → {snapshot['loss_after']:.2f}")
        self.assertGreater(len(self.page["links"]["drawn"]), 200)
        self.assertEqual(self.page["links"]["drawn"], self.page["links"]["expected"])
        first, last = snapshot["tokens"][-1]["probabilities"], snapshot["next_probabilities"]
        for letter in (0, 12, 26):
            self.assertIn(f"{first[letter] * 100:.1f}% → {last[letter] * 100:.1f}%", shown["prediction"][0][letter][0])
        share = snapshot["tokens"][4]["attention_probabilities"][0][2][1]
        self.assertIn(f"{share * 100:.1f}%", shown["attention"][2][4][1])
        self.assertIn(f"{snapshot['loss']:.2f}", self.page["text"]["learning"])
        self.assertIn(f"loss {snapshot['loss']:.3f}", shown["learning"][0][0][0])

    def test_the_event_line_reads_out_the_event_it_names(self):
        line, said = self.page["event"]
        self.assertIn("attention distribution shift, head 1,", line)
        self.assertEqual([cell.split(" | ")[0] for cell in said], ["attention distribution shift, head 1"])

    def test_pointer_and_keyboard_read_the_cell_they_are_on(self):
        for panel, seen in self.page["inspected"].items():
            with self.subTest(panel=panel):
                self.assertEqual(seen["pointed"], [False, seen["last"]])
                self.assertEqual(seen["home"], [False, seen["first"]])
                self.assertEqual((seen["left"], seen["closed"]), (True, True))
        self.assertIn("Next letter “c”", self.page["edge"], "a key that leads nowhere must not move the cursor")

    def test_the_timeline_moves_to_the_step_under_the_pointer_and_by_key(self):
        # A right click does nothing. Third letter, middle of its 11 steps; then one step, one letter on, one back,
        # first, last, back, forward.
        self.assertEqual(self.page["moved"], [58, 27, 28, 39, 28, 0, 58, 57, 58])
        self.assertEqual(self.page["steady"], ["hidden unit 5"] * 3, "a group must keep its number between steps")

    def test_browser_shortcuts_with_arrow_keys_are_left_alone(self):
        self.assertEqual(self.page["shortcuts"], 0)

    def test_letter_gradients_follow_from_the_recorded_odds(self):
        tokens, weights = self.page["record"]["snapshot"]["tokens"], self.page["record"]["tensors"]["before"]["lm_head"]
        for token in tokens:
            errors = [share - (index == token["target_id"]) for index, share in enumerate(token["probabilities"])]
            for column, slope in enumerate(token["stage_gradients"][5]):
                expected = sum(error * row[column] for error, row in zip(errors, weights)) / len(tokens)
                self.assertAlmostEqual(slope, expected, places=12)

    def test_the_actual_letter_is_marked_only_from_the_loss_on(self):
        self.assertEqual(self.page["answered"], [0, 1])

    def test_an_exported_file_opens_with_the_same_picture(self):
        file = self.page["file"]
        self.assertEqual(file["name"], "microgpt-snapshot-1.json")
        self.assertTrue(file["same"])
        self.assertIn("Could not open the snapshot", file["refusal"])
        self.assertTrue(file["kept"], "a refused file must leave the picture alone")

    def test_a_one_letter_name_is_read_out_inside_the_panels(self):
        self.assertEqual(self.page["outside"], [])

    def test_an_older_file_with_block_averages_shows_them(self):
        self.assertEqual(self.page["file"]["averages"], [[["+0.500 | letters out: average of block 1, 1"]]])

    def test_continuous_training_can_be_stopped(self):
        *labels, step = self.page["many"]
        # Under the keyboard cursor new values are shown but not spoken; the reader's own key is.
        self.assertEqual(labels, ["Stop", True, False, "Train 100 names"])
        self.assertTrue(1 < step < 20, step)

    def test_the_strip_is_named_by_its_step_not_its_length(self):
        # The 12th letter has 12 x 4 attention shares, as many as query, key and value have numbers.
        self.assertEqual(self.page["strip"], "attention, 4 heads, item 1")

    def test_a_repeated_message_changes_its_text_to_be_spoken_again(self):
        spoken = self.page["spoken"]
        self.assertEqual(spoken[2].strip(), "Not trained: unsupported characters: 'é'")
        self.assertEqual(spoken[3].strip(), spoken[2])
        self.assertEqual(len(set(spoken)), 4, spoken)

    def test_the_served_page_follows_the_python_model(self):
        live = self.page["live"]
        self.assertEqual(live["waiting"], "SAMPLE DATA · WAITING FOR A NAME")
        self.assertEqual(live["refused"], "Not trained: enter a non-empty name")
        self.assertEqual(live["following"], ["PYTHON MODEL · TRAINING", 3, 3])
        self.assertEqual(live["inspecting"], ["PYTHON MODEL · NOW AT UPDATE 4, SHOWING 3", 3, 3], "stepping back must keep the picture")
        self.assertEqual((live["returned"], live["restarted"]), ([4, 4], [1, 1]))
        self.assertEqual(live["controls"], [[False, False], [True, True]], "a stopped page must not train or stop the next server")
        self.assertEqual(live["stopped"], ["DASHBOARD STOPPED · LAST STATE SHOWN", [["/api/train", '{"name":" "}'], ["/api/stop", None]]])


if __name__ == "__main__":
    unittest.main()
