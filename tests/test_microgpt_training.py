"""Checks what a training run leaves behind in the Python process."""

import gc
from pathlib import Path
import random
import unittest

from core.microgpt_model import Value
from core.microgpt_training import create_model, train_model


ROOT = Path(__file__).resolve().parents[1]


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.model, _, self.token_chars = create_model(ROOT / "input.txt", random.Random(42))

    def train(self, steps):
        train_model(self.model, ["emma"], self.token_chars, len(self.token_chars), steps)

    def test_each_graph_is_freed_without_a_garbage_collection(self):
        # Collection is paused during a run, so a graph that refers to itself would pile up with every update.
        def alive():
            return sum(isinstance(item, Value) for item in gc.get_objects())

        gc.collect()
        gc.disable()
        self.addCleanup(gc.enable)
        before = alive()
        self.train(2)
        self.assertEqual(alive(), before)

    def test_garbage_collection_is_back_on_after_a_run_and_after_an_error(self):
        self.train(1)
        self.assertTrue(gc.isenabled())
        with self.assertRaises(ValueError):
            self.train(0)
        self.assertTrue(gc.isenabled())


if __name__ == "__main__":
    unittest.main()
