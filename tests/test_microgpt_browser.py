import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import unittest

from core.microgpt_collector import StateCollector
from core.microgpt_model import MicroGPTModel, initialize_parameters
from core.microgpt_training import evaluate_document, train_model


ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = ROOT / "microgpt_wall.html"
PARAMETER_GROUPS = (
    "wte",
    "wpe",
    "lm_head",
    "layer0.attn_wq",
    "layer0.attn_wk",
    "layer0.attn_wv",
    "layer0.attn_wo",
    "layer0.mlp_fc1",
    "layer0.mlp_fc2",
)


class GradientCapture:
    def __init__(self, state_dict):
        self.state_dict = state_dict
        self.gradients = None
        self.loss = None

    def capture_forward(self, *args):
        pass

    def capture_prediction(self, *args):
        pass

    def capture_backward(self, loss, learning_rate):
        self.loss = loss.data
        self.gradients = {
            name: [[parameter.grad for parameter in row] for row in self.state_dict[name]]
            for name in PARAMETER_GROUPS
        }

    def finish_update(self, *args):
        return None


def fixed_weight(group_index, row_index, column_index):
    value = (
        (group_index + 1) * 17
        + (row_index + 1) * 7
        + (column_index + 1) * 3
    ) % 29
    return (value - 14) / 1000


def numbers(record):
    """Return every number of a nested record, in one order whatever the order of its keys."""
    if isinstance(record, dict):
        record = [record[key] for key in sorted(record)]
    return [number for item in record for number in numbers(item)] if isinstance(record, list) else [record]


def run_browser_training(html):
    scripts = re.findall(r"<script\b[^>]*>([\s\S]*?)</script\s*>", html, re.IGNORECASE)
    if len(scripts) != 1:
        raise AssertionError(f"expected one inline script, found {len(scripts)}")
    script = scripts[0]
    demo_start = script.index("function demoVector")
    demo_end = script.index("let payload = createDemoPayload()", demo_start)
    provenance_start = script.index("function snapshotProvenance")
    provenance_end = script.index("function createDemoPayload", provenance_start)
    start = script.index("const tokenChars =")
    end = script.index("function normalizePayload(value)")
    model_code = script[provenance_start:provenance_end] + script[start:end]
    normalize_start = end
    normalize_end = script.index("function setupCanvas(canvas)", normalize_start)
    normalize_code = script[normalize_start:normalize_end]
    harness = r"""
const vm = require("node:vm");
const input = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
const demo = vm.runInNewContext(input.demo_code + "\ncreateDemoPayload()");
const element = { textContent: "" };
const context = {
    document: {
        querySelectorAll: () => [],
        getElementById: () => element,
    },
    requestAnimationFrame: callback => callback(),
    payload: {},
    paint() {},
    demo,
    legacyPayload: {
        snapshot: {
            step: 1,
            loss: 1,
            tokens: [],
            last: {
                stage_values: [[0]],
                qkv_values: [{ q: [0], k: [0], v: [0] }],
                attention_probabilities: [[[1]]],
            },
            surfaces: {},
        },
    },
    tokenText: (data, tokenId) => data.token_chars?.[tokenId]
        ?? (tokenId === data.token_chars?.length ? "BOS" : String(tokenId)),
    groups: [
        "wte", "wpe", "lm_head", "layer0.attn_wq", "layer0.attn_wk",
        "layer0.attn_wv", "layer0.attn_wo", "layer0.mlp_fc1", "layer0.mlp_fc2",
    ],
};
const code = input.model_code + input.normalize_code + `
(async () => {
    browserModel = initializeBrowserModel();
    groups.forEach((name, groupIndex) => {
        browserModel.weights[name].forEach((row, rowIndex) => {
            row.forEach((parameter, columnIndex) => {
                const value = ((groupIndex + 1) * 17 + (rowIndex + 1) * 7
                    + (columnIndex + 1) * 3) % 29;
                parameter.data = (value - 14) / 1000;
            });
        });
    });
    browserMoments = {
        first: browserModel.params.map(() => 0),
        second: browserModel.params.map(() => 0),
    };
    const originalBackward = backward;
    let gradients;
    backward = loss => {
        originalBackward(loss);
        gradients = Object.fromEntries(groups.map(name => [
            name,
            browserModel.weights[name].map(row => row.map(parameter => parameter.grad)),
        ]));
    };
    const result = await trainInBrowser("emma");
    const legacy = normalizePayload(legacyPayload);
    const imported = normalizePayload(result);
    let invalidProvenanceRejected = false;
    try {
        normalizePayload({
            ...legacyPayload,
            provenance: {
                format: "microgpt-wall-snapshot",
                version: 1,
                source: "browser-training",
                engine: "javascript-port",
                model: null,
                capture: { token_count: 0, stages: [], included: [], omitted: "invalid" },
            },
        });
    } catch (error) {
        invalidProvenanceRejected = error.message.includes("invalid microGPT snapshot provenance");
    }
    return {
        loss: result.snapshot.loss,
        gradients,
        weights: Object.fromEntries(groups.map(name => [
            name,
            browserModel.weights[name].map(row => row.map(parameter => parameter.data)),
        ])),
        probabilities: result.snapshot.next_probabilities,
        demoProvenance: demo.provenance,
        provenance: result.provenance,
        importedProvenance: imported.provenance,
        legacyProvenance: legacy.provenance,
        invalidProvenanceRejected,
    };
})()
`;
Promise.resolve(vm.runInNewContext(code, context))
    .then(result => process.stdout.write(JSON.stringify(result)))
    .catch(error => {
        process.stderr.write(error.stack || String(error));
        process.exitCode = 1;
    });
"""
    completed = subprocess.run(
        ["node", "-e", harness],
        input=json.dumps({
            "demo_code": script[demo_start:demo_end],
            "model_code": model_code,
            "normalize_code": normalize_code,
        }),
        text=True,
        capture_output=True,
        timeout=120,
    )
    if completed.returncode:
        raise AssertionError(completed.stderr)
    return json.loads(completed.stdout)


class StandaloneHtmlTests(unittest.TestCase):
    def test_dashboard_has_no_server_or_external_asset_dependency(self):
        html = HTML_PATH.read_text(encoding="utf-8")
        for pattern in (
            r"<script\b[^>]*\bsrc\s*=",
            r"<link\b[^>]*\bhref\s*=",
            r"@import\b",
            r"\bfetch\s*\(",
            r"\bXMLHttpRequest\b",
            r"\bWebSocket\b",
            r"\bEventSource\b",
            r"https?://",
            r"/api/",
        ):
            with self.subTest(pattern=pattern):
                self.assertIsNone(re.search(pattern, html, re.IGNORECASE))
        self.assertIn("setTrainingControls(true)", html)
        self.assertIn("SAMPLE DEMO · SYNTHETIC DATA", html)
        self.assertIn("LOCAL MODEL · BROWSER PORT", html)

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for browser/Python parity")
    def test_browser_port_matches_python_forward_backward_adam_and_prediction(self):
        html = HTML_PATH.read_text(encoding="utf-8")
        browser = run_browser_training(html)
        self.assertEqual(browser["demoProvenance"]["source"], "synthetic-demo")
        self.assertIn("model execution", browser["demoProvenance"]["capture"]["omitted"])
        self.assertEqual(browser["provenance"]["source"], "browser-training")
        self.assertEqual(browser["provenance"]["engine"], "javascript-port")
        self.assertEqual(browser["provenance"]["capture"]["token_count"], 5)
        self.assertIn("full parameter tensors", browser["provenance"]["capture"]["omitted"])
        self.assertEqual(browser["importedProvenance"]["source"], "browser-training")
        self.assertEqual(browser["legacyProvenance"]["source"], "imported-legacy")
        self.assertTrue(browser["invalidProvenanceRejected"])

        from core.microgpt_training import load_documents

        documents = load_documents(ROOT / "input.txt")
        token_chars = sorted(set("".join(documents)))
        self.assertEqual(token_chars, list("abcdefghijklmnopqrstuvwxyz"))
        bos = len(token_chars)
        state_dict = initialize_parameters(bos + 1, random.Random(0))
        for group_index, name in enumerate(PARAMETER_GROUPS):
            for row_index, row in enumerate(state_dict[name]):
                for column_index, parameter in enumerate(row):
                    parameter.data = fixed_weight(group_index, row_index, column_index)

        model = MicroGPTModel(state_dict, n_head=4)
        observer = GradientCapture(state_dict)
        train_model(
            model,
            ["emma"],
            token_chars,
            bos,
            1,
            observer=observer,
            decay_steps=0,
        )
        python_weights = {
            name: [[parameter.data for parameter in row] for row in state_dict[name]]
            for name in PARAMETER_GROUPS
        }
        _, python_probabilities = evaluate_document(model, "emma", token_chars, bos)

        self.assertAlmostEqual(browser["loss"], observer.loss, delta=1e-10)
        for name in PARAMETER_GROUPS:
            for row_index, row in enumerate(observer.gradients[name]):
                for column_index, gradient in enumerate(row):
                    self.assertAlmostEqual(
                        browser["gradients"][name][row_index][column_index],
                        gradient,
                        delta=1e-10,
                        msg=f"gradient mismatch at {name}[{row_index},{column_index}]",
                    )
            for row_index, row in enumerate(python_weights[name]):
                for column_index, weight in enumerate(row):
                    self.assertAlmostEqual(
                        browser["weights"][name][row_index][column_index],
                        weight,
                        delta=1e-10,
                        msg=f"weight mismatch at {name}[{row_index},{column_index}]",
                    )
        for token_id, probability in enumerate(python_probabilities):
            self.assertAlmostEqual(
                browser["probabilities"][token_id],
                probability,
                delta=1e-10,
                msg=f"next-token probability mismatch for token {token_id}",
            )

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for browser/Python parity")
    def test_several_updates_stay_equal_to_python(self):
        # One update cannot check Adam's decay rates: bias correction cancels them in the first step.
        names = ["emma", "mia", "olivia", "bo"]
        script = re.findall(r"<script\b[^>]*>([\s\S]*?)</script\s*>", HTML_PATH.read_text(encoding="utf-8"))[0]
        code = (
            script[script.index("function snapshotProvenance"):script.index("function createDemoPayload")]
            + script[script.index("const tokenChars ="):script.index("function normalizePayload(value)")]
            + """
browserModel = initializeBrowserModel();
groups.forEach((name, group) => browserModel.weights[name].forEach((row, r) => row.forEach((parameter, c) => {
    parameter.data = (((group + 1) * 17 + (r + 1) * 7 + (c + 1) * 3) % 29 - 14) / 1000;
})));
browserMoments = { first: browserModel.params.map(() => 0), second: browserModel.params.map(() => 0) };
const records = names.map(name => trainInBrowser(name).snapshot), losses = records.map(record => record.loss);
({ losses, tokens: records.at(-1).tokens, weights: Object.fromEntries(groups.map(name => [name, browserModel.weights[name].map(row => row.map(value => value.data))])) })"""
        )
        harness = (
            'const { code, names, groups } = JSON.parse(require("node:fs").readFileSync(0, "utf8"));'
            'process.stdout.write(JSON.stringify(require("node:vm").runInNewContext(code, { names, groups })));'
        )
        done = subprocess.run(
            ["node", "-e", harness],
            input=json.dumps({"code": code, "names": names, "groups": PARAMETER_GROUPS}),
            text=True, capture_output=True, timeout=60,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        browser = json.loads(done.stdout)

        token_chars = list("abcdefghijklmnopqrstuvwxyz")
        state_dict = initialize_parameters(27, random.Random(0))
        for group_index, name in enumerate(PARAMETER_GROUPS):
            for row_index, row in enumerate(state_dict[name]):
                for column_index, parameter in enumerate(row):
                    parameter.data = fixed_weight(group_index, row_index, column_index)
        losses, collector = [], StateCollector(state_dict)
        train_model(
            MicroGPTModel(state_dict, n_head=4), names, token_chars, 26, len(names),
            observer=collector, decay_steps=0, on_update=lambda _step, loss, _snapshot, _observer: losses.append(loss.data),
        )
        for mine, expected in zip(browser["losses"], losses, strict=True):
            self.assertAlmostEqual(mine, expected, delta=1e-9)
        worst = max(
            abs(browser["weights"][name][r][c] - parameter.data)
            for name in PARAMETER_GROUPS
            for r, row in enumerate(state_dict[name])
            for c, parameter in enumerate(row)
        )
        self.assertLess(worst, 1e-9)
        drawn = ("stage_values", "stage_gradients", "qkv_values", "attention_probabilities", "logits", "probabilities")
        for mine, expected in zip(browser["tokens"], collector.latest["tokens"], strict=True):
            for key in drawn:
                pairs = zip(numbers(mine[key]), numbers(expected[key]), strict=True)
                self.assertLess(max(abs(left - right) for left, right in pairs), 1e-9, key)


if __name__ == "__main__":
    unittest.main()
