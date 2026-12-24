import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import unittest
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from microgpt_interactive import InteractiveTrainer
from core.microgpt_training import evaluate_document, next_token_distribution
from core.microgpt_wall import LIVE_BRIDGE, LiveDashboard


ROOT = Path(__file__).resolve().parents[1]


class LiveDashboardTests(unittest.TestCase):
    def setUp(self):
        self.trainer = InteractiveTrainer(port=0)
        self.dashboard = self.trainer.dashboard

    def tearDown(self):
        self.dashboard.stop_event.set()
        self.dashboard.server.shutdown()
        self.dashboard.server.server_close()
        self.dashboard.thread.join(timeout=1)

    def get(self, path):
        with urlopen(self.dashboard.url + path, timeout=5) as response:
            return response.read().decode("utf-8")

    def test_served_page_follows_python_state(self):
        page = self.get("")
        self.assertIn(LIVE_BRIDGE, page)
        self.assertLess(page.index("function normalizePayload"), page.index(LIVE_BRIDGE))

    def test_latest_state_has_python_provenance_and_no_history(self):
        self.assertIsNone(json.loads(self.get("api/latest"))["snapshot"])
        self.trainer.train_name("emma")

        latest = json.loads(self.get("api/latest"))
        self.assertEqual(latest["snapshot"]["step"], 1)
        self.assertEqual(latest["provenance"]["source"], "python-training")
        self.assertEqual(latest["provenance"]["capture"]["token_count"], 5)
        self.assertNotIn("history", latest)
        self.assertEqual(len(json.loads(self.get("api/state"))["history"]), 1)

    def test_latest_state_carries_every_weight_and_per_letter_records(self):
        self.trainer.train_name("mia")
        original = {
            name: [[value.data for value in row] for row in matrix]
            for name, matrix in self.trainer.model.state_dict.items()
        }
        self.trainer.train_name("emma")
        latest = json.loads(self.get("api/latest"))
        for name, matrix in original.items():
            # Not assertEqual: printing the difference of whole matrices takes minutes.
            self.assertTrue(latest["tensors"]["before"][name] == matrix, f"wrong weights before the update in {name}")
        for name, matrix in latest["tensors"]["gradient"].items():
            values = [value for row in matrix for value in row]
            rms = math.sqrt(sum(value * value for value in values) / len(values))
            self.assertAlmostEqual(rms, latest["snapshot"]["group_stats"][name]["gradient"]["rms"], places=12)
        weights = self.trainer.model.state_dict
        for name, matrix in weights.items():
            for row, values in enumerate(matrix):
                self.assertEqual(latest["tensors"]["after"][name][row], [value.data for value in values])
        for position, token in enumerate(latest["snapshot"]["tokens"]):
            self.assertEqual([len(head) for head in token["attention_probabilities"][0]], [position + 1] * 4)
            self.assertEqual(len(token["qkv_values"][0]["v"]), 16)
            self.assertEqual(len(token["probabilities"]), 27)
        self.assertNotIn("full parameter tensors", latest["provenance"]["capture"]["omitted"])
        self.assertIn("full parameter tensors", json.loads(self.get("api/state"))["provenance"]["capture"]["omitted"])

    def test_loss_after_the_update_is_measured_on_the_updated_model(self):
        # The loss the training loop reports for a name is the one this function must give just before it.
        for name in ("a", "emma"):
            expected, _ = evaluate_document(self.trainer.model, name, self.trainer.token_chars, self.trainer.bos)
            self.assertAlmostEqual(self.trainer.train_name(name)["loss"], expected, places=12)
        snapshot = self.trainer.train_name("emma")
        loss, probabilities = evaluate_document(self.trainer.model, "emma", self.trainer.token_chars, self.trainer.bos)
        self.assertEqual(snapshot["loss_after"], loss)
        self.assertEqual(
            probabilities,
            next_token_distribution(self.trainer.model, "emma", self.trainer.token_chars, self.trainer.bos),
        )
        self.assertLess(snapshot["loss_after"], snapshot["loss"])

    def test_curve_lists_each_update_once_and_can_be_read_in_pieces(self):
        for name in ("emma", "mia", "ava"):
            self.trainer.train_name(name)
        whole = json.loads(self.get("api/curve"))
        self.assertEqual([entry["step"] for entry in whole["entries"]], [1, 2, 3])
        self.assertEqual([entry["input_text"] for entry in whole["entries"]], ["emma", "mia", "ava"])
        rest = json.loads(self.get("api/curve?from=2"))
        self.assertEqual((rest["total"], rest["entries"]), (3, whole["entries"][2:]))
        with self.assertRaises(HTTPError) as refused:
            self.get("api/curve?from=x")
        self.assertEqual(refused.exception.code, 400)
        refused.exception.close()


    def test_while_training_the_previous_record_keeps_its_own_name(self):
        self.trainer.train_name("emma")
        published = []
        publish = self.dashboard.publish

        def record(*arguments, **options):
            publish(*arguments, **options)
            latest = json.loads(self.dashboard.latest_bytes)
            published.append((latest["status"], latest["snapshot"]["step"], latest["input_text"]))

        self.dashboard.publish = record
        self.trainer.train_name("mia")
        self.assertEqual(published, [("training", 1, "emma"), ("ready", 2, "mia")])

    def test_a_restarted_server_is_recognizable(self):
        run = json.loads(self.get("api/latest"))["run"]
        self.assertEqual(json.loads(self.get("api/curve"))["run"], run)
        other = LiveDashboard(port=0)
        self.addCleanup(other.close)
        self.assertNotEqual(other.run, run)

    def test_stop_refuses_later_requests_at_once(self):
        dashboard = LiveDashboard(port=0)
        with urlopen(Request(dashboard.url + "api/stop", method="POST"), timeout=5) as response:
            self.assertEqual(response.status, 204)
        self.assertTrue(dashboard.stop_event.wait(5))
        dashboard.thread.join(timeout=5)
        deadline = time.monotonic() + 5
        while dashboard.server.socket.fileno() != -1 and time.monotonic() < deadline:
            time.sleep(0.01)
        with self.assertRaises(URLError):
            urlopen(dashboard.url + "api/latest", timeout=2)


class LiveRunTests(unittest.TestCase):
    """A training run started from the command line must send the page complete, correctly named records."""

    def finished_run(self):
        process = subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "microgpt_app.py"), "reality", "--steps", "3", "--dashboard", "--dashboard-port", "0"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        lines = []
        for line in process.stdout:
            lines.append(line)
            if "Dashboard stays available" in line:
                break
        url = re.search(r"http://\S+", "".join(lines))
        self.assertIsNotNone(url, "".join(lines)[-2000:])
        payloads = []
        for path in ("api/latest", "api/curve"):
            with urlopen(url.group() + path, timeout=5) as response:
                payloads.append(json.load(response))
        return payloads

    def test_unified_entry_point(self):
        latest, curve = self.finished_run()
        letters = [token["token_id"] for token in latest["snapshot"]["tokens"][1:]]
        self.assertEqual("".join(latest["token_chars"][letter] for letter in letters), latest["input_text"])
        self.assertEqual(sorted(latest["tensors"]), ["after", "before", "gradient"])
        self.assertEqual(latest["status"], "complete")
        self.assertEqual([entry["step"] for entry in curve["entries"]], [1, 2, 3])
        self.assertEqual(curve["entries"][-1]["input_text"], latest["input_text"])
        self.assertEqual(len({entry["input_text"] for entry in curve["entries"]}), 3)


@unittest.skipUnless(shutil.which("node"), "Node.js is required to check the page scripts")
class PageScriptTests(unittest.TestCase):
    def test_bridge_is_valid_javascript(self):
        script = LIVE_BRIDGE.split("<script>")[1].split("</script>")[0]
        done = subprocess.run(["node", "--check", "-"], input=script, text=True, capture_output=True, timeout=20)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_links_add_up_for_the_python_model_too(self):
        trainer = InteractiveTrainer(port=0)
        self.addCleanup(trainer.dashboard.close)
        trainer.train_name("mia")
        trainer.train_name("emma")
        script = re.findall(r"<script\b[^>]*>([\s\S]*?)</script\s*>", (ROOT / "microgpt_wall.html").read_text(encoding="utf-8"))[0]
        code = (
            script[script.index("function snapshotProvenance"):script.index("function createDemoPayload")]
            + script[script.index("function normalizePayload(value)"):script.index("function setupCanvas(canvas)")]
            + """
const trace = buildTrace(normalizePayload(data)), sum = row => row.reduce((total, value) => total + value, 0);
let worst = 0;
trace.letters.forEach((letter, position) => {
    const [mixed, first, second, scores] = signalMatrices(trace, position), [embedded, , attended, , hidden, output] = letter.stages;
    const compare = (value, expected) => { worst = Math.max(worst, Math.abs(value - expected)); };
    attended.forEach((value, row) => compare(value, sum(mixed[row]) + embedded[row]));
    hidden.forEach((value, row) => compare(value, Math.max(0, sum(first[row]))));
    output.forEach((value, row) => compare(value, sum(second[row]) + attended[row]));
    letter.logits.forEach((value, row) => compare(value, sum(scores[row])));
});
[trace.replayable, trace.letters.length, trace.frames, worst]"""
        )
        harness = (
            'const { code, data } = JSON.parse(require("node:fs").readFileSync(0, "utf8"));'
            'process.stdout.write(JSON.stringify(require("node:vm").runInNewContext(code, { data: JSON.parse(data) })));'
        )
        done = subprocess.run(
            ["node", "-e", harness],
            input=json.dumps({"code": code, "data": trainer.dashboard.latest_bytes.decode("utf-8")}),
            text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        replayable, letters, frames, worst = json.loads(done.stdout)
        self.assertEqual((replayable, letters, frames), (True, 5, 59))
        self.assertLess(worst, 1e-12)


if __name__ == "__main__":
    unittest.main()
