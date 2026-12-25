"""Runs the command the way a user does and reads what its page receives."""

import json
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen


APP_PATH = Path(__file__).resolve().parents[1] / "microgpt_app.py"


def original_run(steps):
    """Run microgpt.py with fewer updates and return the losses and the names it prints."""
    path = APP_PATH.with_name("microgpt.py")
    source = path.read_text(encoding="utf-8").replace("num_steps = 1000", f"num_steps = {steps}")
    command = [sys.executable, "-c", f"__file__ = {str(path)!r}\n{source}"]
    output = subprocess.run(command, capture_output=True, text=True, timeout=60).stdout
    return re.findall(r"loss ([\d.]+)", output), re.findall(r"sample +\d+: (.*)", output)


class TrainingRunTests(unittest.TestCase):
    def start(self, steps=None):
        command = [APP_PATH, "--steps", str(steps)] if steps else [APP_PATH.with_name("microgpt_interactive.py")]
        # A suite started in the background ignores Ctrl+C and would hand that on to the command.
        listen = None if sys.platform == "win32" else lambda: signal.signal(signal.SIGINT, signal.SIG_DFL)
        process = subprocess.Popen(
            [sys.executable, *command, "--port", "0"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, preexec_fn=listen,
        )
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        # Reading the output below must not wait forever on a command that stalls or says something else.
        limit = threading.Timer(60, process.kill)
        limit.start()
        self.addCleanup(limit.cancel)
        # The address comes first and at once, even when the output goes to a pipe.
        first = process.stdout.readline()
        url = re.search(r"http://\S+", first)
        self.assertIsNotNone(url, first)
        return process, url.group()

    @staticmethod
    def read(url):
        with urlopen(url, timeout=10) as response:
            return json.load(response)

    def test_a_finished_run_sends_complete_records_and_prints_names(self):
        process, url = self.start(3)
        losses, made_up = original_run(3)
        printed = []
        for line in process.stdout:
            printed.append(line)
            if "The page stays available" in line:
                break
        names = [line for line in printed if line.startswith("  ")]
        self.assertEqual([line.strip() for line in names], made_up, "".join(printed))

        latest, curve = self.read(url + "api/latest"), self.read(url + "api/curve")
        letters = [token["token_id"] for token in latest["snapshot"]["tokens"][1:]]
        self.assertEqual("".join(latest["token_chars"][letter] for letter in letters), latest["input_text"])
        self.assertEqual(sorted(latest["tensors"]), ["after", "before", "gradient"])
        self.assertIn("loss and prediction after the update", latest["provenance"]["capture"]["omitted"])
        self.assertEqual(latest["status"], "complete")
        self.assertEqual([entry["step"] for entry in curve["entries"]], [1, 2, 3])
        self.assertEqual([f"{entry['loss']:.4f}" for entry in curve["entries"]], losses)
        self.assertEqual(curve["entries"][-1]["input_text"], latest["input_text"])
        self.assertEqual(len({entry["input_text"] for entry in curve["entries"]}), 3)

        with urlopen(Request(url + "api/stop", method="POST"), timeout=10) as response:
            self.assertEqual(response.status, 204)
        self.assertEqual(process.wait(timeout=20), 0)

    def test_the_stop_button_ends_a_run_that_is_still_training(self):
        process, url = self.start(100000)
        with urlopen(Request(url + "api/stop", method="POST"), timeout=10) as response:
            self.assertEqual(response.status, 204)
        output, _ = process.communicate(timeout=20)
        self.assertEqual(process.returncode, 0, output)
        self.assertRegex(output, r"Stopped after \d+ of 100000 updates")

    def test_events_reach_the_page_in_order(self):
        # With seed 42 the 25th update has events, and there are more in all than the page is sent.
        process, url = self.start(25)
        while "Names made up" not in process.stdout.readline():
            self.assertIsNone(process.poll(), "the command ended early")
        steps = [event["step"] for event in self.read(url + "api/latest")["events"]]
        self.assertEqual(steps[-1], 25)
        self.assertEqual(steps, sorted(steps))

    @unittest.skipIf(sys.platform == "win32", "sends a POSIX signal")
    def test_ctrl_c_ends_a_run_without_a_traceback(self):
        for steps, moment in ((100000, None), (1, "Names made up")):
            with self.subTest(moment=moment or "training"):
                process, _ = self.start(steps)
                while moment and moment not in process.stdout.readline():
                    self.assertIsNone(process.poll(), "the command ended early")
                process.send_signal(signal.SIGINT)
                output, _ = process.communicate(timeout=20)
                self.assertEqual(process.returncode, 0, output)
                self.assertNotIn("Traceback", output)
                self.assertRegex(output, rf"Stopped after \d+ of {steps} updates")

    @unittest.skipIf(sys.platform == "win32", "sends a POSIX signal")
    def test_the_interactive_command_trains_the_names_it_is_sent(self):
        process, url = self.start()
        self.assertEqual(self.read(Request(url + "api/train", b'{"name": "Mia"}')), {"status": "trained", "step": 1})
        with self.assertRaises(HTTPError) as refused:
            self.read(Request(url + "api/train", b'{"name": "m1a"}'))
        with refused.exception as error:
            self.assertEqual((error.code, json.load(error)), (400, {"error": "unsupported characters: '1'"}))
        self.assertEqual(self.read(url + "api/latest")["input_text"], "mia")
        process.send_signal(signal.SIGINT)
        output, _ = process.communicate(timeout=20)
        self.assertEqual((process.returncode, output), (0, ""))

    def test_unusable_options_are_refused_before_training(self):
        for options in (["--steps", "0"], ["--port", "70000"]):
            with self.subTest(options=options):
                done = subprocess.run(
                    [sys.executable, str(APP_PATH), *options], capture_output=True, text=True, timeout=20
                )
                self.assertEqual(done.returncode, 2)
                self.assertIn("must be", done.stderr)

    def test_a_port_in_use_is_refused_without_a_traceback(self):
        with socket.create_server(("127.0.0.1", 0)) as other:
            for command in (APP_PATH, APP_PATH.with_name("microgpt_interactive.py")):
                with self.subTest(command=command.name):
                    done = subprocess.run(
                        [sys.executable, str(command), "--port", str(other.getsockname()[1])],
                        capture_output=True, text=True, timeout=20,
                    )
                    self.assertEqual(done.returncode, 2, done.stderr)
                    self.assertIn("error: cannot start", done.stderr)


if __name__ == "__main__":
    unittest.main()
