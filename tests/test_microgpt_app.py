from pathlib import Path
import subprocess
import sys
import unittest


APP_PATH = Path(__file__).resolve().parents[1] / "microgpt_app.py"
VARIANTS = ("live", "evolved", "space", "observatory", "reality")


class UnifiedEntryPointTests(unittest.TestCase):
    def test_root_help_lists_available_variants(self):
        result = subprocess.run(
            [sys.executable, str(APP_PATH), "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for variant in VARIANTS:
            self.assertIn(variant, result.stdout)

    def test_each_variant_exposes_its_options_without_starting_training(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                result = subprocess.run(
                    [sys.executable, str(APP_PATH), variant, "--help"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--steps", result.stdout)

    def test_each_variant_trains_and_exits_cleanly(self):
        processes = {
            variant: subprocess.Popen(
                [sys.executable, str(APP_PATH), variant, "--steps", "1"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for variant in VARIANTS
        }
        for variant, process in processes.items():
            with self.subTest(variant=variant):
                stdout, stderr = process.communicate(timeout=60)
                self.assertEqual(process.returncode, 0, stderr)
                self.assertIn("sample 20:", stdout)
                if variant != "live":
                    self.assertIn("inference weight check: unchanged", stdout)
