import json
from pathlib import Path
import random
import unittest

from microgpt_interactive import InteractiveTrainer
from core.microgpt_training import create_model, evaluate_document, train_model


class InteractiveTrainerTests(unittest.TestCase):
    def setUp(self):
        self.trainer = InteractiveTrainer(port=0)

    def tearDown(self):
        dashboard = self.trainer.dashboard
        dashboard.stop_event.set()
        dashboard.server.shutdown()
        dashboard.server.server_close()
        dashboard.thread.join(timeout=1)

    def test_training_updates_weights_and_predicts_from_updated_model(self):
        original_weights = [parameter.data for parameter in self.trainer.model.params]

        snapshot = self.trainer.train_name("Emma")

        self.assertEqual(self.trainer.step, 1)
        self.assertEqual(snapshot["input_text"], "emma")
        self.assertGreater(snapshot["loss"], 0)
        self.assertTrue(
            any(parameter.data != original for parameter, original in zip(self.trainer.model.params, original_weights))
        )
        _, probabilities = evaluate_document(
            self.trainer.model,
            "emma",
            self.trainer.token_chars,
            self.trainer.bos,
        )
        expected_token = max(range(len(probabilities)), key=probabilities.__getitem__)
        expected_text = (
            "BOS"
            if expected_token == self.trainer.bos
            else self.trainer.token_chars[expected_token]
        )
        self.assertEqual(snapshot["next_prediction"]["token"], expected_text)
        self.assertEqual(len(snapshot["next_prediction"]["top"]), 5)
        json.dumps(snapshot, allow_nan=False)

    def test_names_entered_one_by_one_train_like_one_run(self):
        names = ["mia"] * 9 + ["zzzzzzzzzzzzzzz"]
        for name in names:
            self.trainer.train_name(name)
        dataset = Path(__file__).resolve().parents[1] / "input.txt"
        model, _, token_chars = create_model(dataset, random.Random(42))
        train_model(model, names, token_chars, len(token_chars), len(names), decay_steps=0)
        self.assertTrue([item.data for item in self.trainer.model.params] == [item.data for item in model.params])
        self.assertEqual(json.loads(self.trainer.dashboard.latest_bytes)["events"][-1]["step"], 10)

    def test_unsupported_name_does_not_update_model(self):
        original_weights = [parameter.data for parameter in self.trainer.model.params]

        with self.assertRaisesRegex(ValueError, "unsupported characters"):
            self.trainer.train_name("!")

        self.assertEqual(self.trainer.step, 0)
        self.assertEqual(
            [parameter.data for parameter in self.trainer.model.params],
            original_weights,
        )


if __name__ == "__main__":
    unittest.main()
