"""Checks what the page derives from a recorded update: link values, replay steps, rankings and exported records."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "microgpt_wall.html").read_text(encoding="utf-8")

HARNESS = r"""
const code = require("node:fs").readFileSync(0, "utf8") + `
const worst = pairs => Math.max(...pairs.map(([left, right]) => Math.abs(left - right)));
const sum = row => row.reduce((total, value) => total + value, 0);
const records = {};
for (const name of ["emma", "a", "maximilianoabcd"]) records[name] = attachTensors(trainInBrowser(name), browserTensors);
const longest = records.maximilianoabcd, trace = buildTrace(longest);

let linkError = 0;
trace.letters.forEach((letter, position) => {
    const [mixed, first, second, scores] = signalMatrices(trace, position);
    const [embedded, , attended, , hidden, output] = letter.stages;
    linkError = Math.max(
        linkError,
        worst(attended.map((value, row) => [value, sum(mixed[row]) + embedded[row]])),
        worst(hidden.map((value, row) => [value, Math.max(0, sum(first[row]))])),
        worst(output.map((value, row) => [value, sum(second[row]) + attended[row]])),
        worst(letter.logits.map((value, row) => [value, sum(scores[row])]))
    );
});
const updatedWeights = { ...trace, tensors: { ...trace.tensors, before: trace.tensors.after } };
const wrongError = worst(trace.letters.at(-1).logits.map((value, row) => [value, sum(signalMatrices(updatedWeights, 15)[3][row])]));

// The strongest links again, picked independently of the page's own sort.
let linkMistakes = 0;
trace.letters.forEach((letter, position) => signalLinks(trace, position).steps.forEach((step, index) => {
    const matrix = signalMatrices(trace, position)[index], hidden = letter.stages[4];
    const sizes = matrix.flatMap((row, target) => row.filter(value => value && (index !== 1 || hidden[target] > 0)).map(Math.abs)).sort((a, b) => b - a);
    const drawn = step.shown.map(link => Math.abs(link.value)).sort((a, b) => b - a);
    if (JSON.stringify(drawn) !== JSON.stringify(sizes.slice(0, 60)) || step.largest !== sizes[0]) linkMistakes++;
    if (step.shown.some(link => matrix[link.target][link.source] !== link.value)) linkMistakes++;
    if (index === 1 && step.shown.some(link => hidden[link.target] <= 0)) linkMistakes++;
}));

const tensors = longest.tensors;
const cells = weightNames.flatMap(name => tensors.before[name].flatMap((row, r) => row.map((value, c) => [name, r, c])));
const first = rankUpdates(buildTrace(records.emma)), third = rankUpdates(trace);
const sizes = cells.map(([name, r, c]) => Math.abs(tensors.after[name][r][c] - tensors.before[name][r][c])).sort((a, b) => b - a);
const rmsError = Math.max(...weightNames.map(name => Math.abs(
    rms(tensors.gradient[name].flat()) - longest.snapshot.group_stats[name].gradient.rms
)));

const frames = Array.from({ length: trace.frames }, (_, index) => frameAt(trace, index));
const imported = normalizePayload(JSON.parse(JSON.stringify(longest)));
const damaged = JSON.parse(JSON.stringify(longest));
damaged.tensors.after.wpe[3].pop();
let refusal = "";
try { normalizePayload(damaged); } catch (error) { refusal = error.message; }

const refused = change => {
    const copy = JSON.parse(JSON.stringify(longest));
    change(copy);
    try { return buildTrace(normalizePayload(copy)); } catch (error) { return error.message; }
};
const hostile = {
    loss: refused(copy => { copy.snapshot.loss = 1e308; }),
    history: (() => { const copy = JSON.parse(JSON.stringify(longest)); copy.history[0].loss = 1e308; return normalizePayload(copy).history.length; })(),
    heads: refused(copy => { copy.snapshot.tokens[2].attention_probabilities[0].pop(); }).replayable,
    events: normalizePayload({ ...longest, events: [{ kind: 5, tensor: "wte", step: 1 }, null, { kind: "a", tensor: "wte", step: 1 }] }).events.length,
    required: ["step", "loss", "tokens", "last"].map(key => refused(copy => { delete copy.snapshot[key]; })),
    prediction: normalizePayload({ ...longest, next_prediction: { token: "a", probability: 1 } }).next_prediction ?? null
};
const unfinished = { ...longest, snapshot: { ...longest.snapshot, next_probabilities: undefined } };
const bare = { ...longest, tensors: undefined }, older = JSON.parse(JSON.stringify(bare));
older.snapshot.tokens.forEach(token => { delete token.qkv_values; delete token.attention_probabilities; });
const olderTrace = buildTrace(older);
({
    linkError, wrongError, rmsError, linkMistakes, hostile,
    unfinished: [buildTrace(unfinished).frames, stageNames[frameAt(buildTrace(unfinished), buildTrace(unfinished).frames - 1).stage]],
    scales: [[0.0100257, 1.05], [0.0106, 1.05], [0.103], [9]].map(([value, slack]) => niceScale(value, [0.01, 0.03, 0.1, 0.25], slack)),
    parameters: cells.length,
    first: { tied: first.tied, equal: first.equal, top: first.top.length },
    third: { tied: third.tied, top: third.top.map(move => move.size), expected: sizes.slice(0, 42) },
    frames: frames.length,
    order: frames.map(({ position, stage }) => position * 100 + stage),
    shortFrames: buildTrace(records.a).frames,
    losses: Object.fromEntries(Object.entries(records).map(([name, record]) => [name, [record.snapshot.loss, record.snapshot.loss_after]])),
    history: longest.history.map(entry => [entry.step, entry.input_text, entry.loss, entry.loss_after]),
    firstHistory: records.emma.history.length,
    recordKeys: Object.keys(longest.snapshot),
    omitted: longest.provenance.capture.omitted,
    importedTensors: JSON.stringify(imported.tensors) === JSON.stringify(tensors),
    refusal,
    bareLinks: signalMatrices(buildTrace(bare), 3),
    older: { replayable: olderTrace.replayable, frames: olderTrace.frames, lastAttention: Boolean(olderTrace.letters.at(-1).attention), firstAttention: olderTrace.letters[0].attention },
    broken: [[], [null], [{ token_id: 3 }], [{ token_id: 3, stage_values: [[1], "x"], qkv_values: 7, attention_probabilities: {} }]]
        .map(tokens => buildTrace({ snapshot: { tokens, last: {} } }).replayable),
    average: movingAverage([4, 2, 6, 8], 2)
})`;
process.stdout.write(JSON.stringify(require("node:vm").runInNewContext(code)));
"""


@unittest.skipUnless(shutil.which("node"), "Node.js is required to run the page's functions")
class ReplayRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script = re.findall(r"<script\b[^>]*>([\s\S]*?)</script\s*>", HTML)[0]
        code = (
            script[script.index("function snapshotProvenance"):script.index("function createDemoPayload")]
            + script[script.index("const tokenChars ="):script.index("function setupCanvas(canvas)")]
        )
        done = subprocess.run(["node", "-e", HARNESS], input=code, text=True, capture_output=True, timeout=60)
        if done.returncode:
            raise AssertionError(done.stderr)
        cls.result = json.loads(done.stdout)

    def test_links_add_up_to_the_recorded_forward_pass(self):
        self.assertLess(self.result["linkError"], 1e-12)
        self.assertGreater(self.result["wrongError"], 1e-3, "weights after the update must not reproduce the pass")

    def test_drawn_links_are_the_strongest_ones(self):
        self.assertEqual(self.result["linkMistakes"], 0)

    def test_malformed_files_are_refused_or_trimmed(self):
        hostile = self.result["hostile"]
        self.assertEqual(hostile["required"], ["JSON does not contain a compatible microGPT snapshot."] * 4)
        self.assertIn("impossible loss", hostile["loss"])
        self.assertEqual(hostile["history"], 2)
        self.assertFalse(hostile["heads"])
        self.assertEqual(hostile["events"], 1)
        self.assertIsNone(hostile["prediction"])

    def test_replay_stops_at_adam_without_an_updated_prediction(self):
        self.assertEqual(self.result["unfinished"], [16 * 11 + 3, "adam"])

    def test_brightness_scale_tolerates_a_small_overshoot(self):
        self.assertEqual(self.result["scales"], [0.01, 0.03, 0.25, 9], "only color scales may overshoot")

    def test_every_parameter_is_covered(self):
        self.assertEqual(self.result["parameters"], 4192)
        self.assertLess(self.result["rmsError"], 1e-15)

    def test_first_adam_step_is_reported_as_tied_and_later_ones_are_ranked(self):
        first, third = self.result["first"], self.result["third"]
        self.assertTrue(first["tied"])
        self.assertEqual(first["top"], 0)
        self.assertGreater(first["equal"], 3000)
        self.assertFalse(third["tied"])
        self.assertEqual(third["top"], third["expected"])

    def test_replay_visits_every_operation_once_in_order(self):
        self.assertEqual(self.result["frames"], 16 * 11 + 4)
        self.assertEqual(self.result["shortFrames"], 2 * 11 + 4)
        expected = [position * 100 + stage for position in range(16) for stage in range(11)]
        self.assertEqual(self.result["order"], expected + [1511, 1512, 1513, 1514])

    def test_loss_is_recorded_before_and_after_each_update(self):
        before, after = self.result["losses"]["emma"]
        self.assertAlmostEqual(before, 3.309, places=3)
        self.assertAlmostEqual(after, 2.886, places=3)
        self.assertEqual([entry[:2] for entry in self.result["history"]], [[1, "emma"], [2, "a"], [3, "maximilianoabcd"]])
        self.assertEqual(self.result["history"][0][2:], [before, after])
        self.assertEqual(self.result["firstHistory"], 1, "an earlier record must not grow later entries")

    def test_exported_record_reopens_with_every_weight(self):
        self.assertTrue(self.result["importedTensors"])
        self.assertIn("incomplete weight matrices", self.result["refusal"])
        self.assertNotIn("full parameter tensors", self.result["omitted"])
        self.assertNotIn("tensors", self.result["recordKeys"])

    def test_missing_data_is_reported_as_missing(self):
        self.assertIsNone(self.result["bareLinks"])
        self.assertEqual(self.result["older"], {"replayable": False, "frames": 1, "lastAttention": True, "firstAttention": None})
        self.assertEqual(self.result["broken"], [False] * 4)

    def test_average_uses_a_sliding_window(self):
        self.assertEqual(self.result["average"], [4, 3, 4, 7])

    def test_built_in_names_come_from_the_dataset(self):
        block = re.search(r"const trainingNames = `([^`]+)`", HTML).group(1).split()
        dataset = set((ROOT / "input.txt").read_text(encoding="utf-8").split())
        self.assertEqual(len(block), 1000)
        self.assertEqual(len(set(block)), 1000)
        self.assertLessEqual(set(block), dataset)

    def test_page_does_not_redraw_on_a_timer(self):
        self.assertNotIn("setInterval", HTML)
        self.assertNotIn("function animate(", HTML)


if __name__ == "__main__":
    unittest.main()
