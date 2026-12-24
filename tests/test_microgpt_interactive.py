import json
import unittest

from microgpt_interactive import InteractiveTrainer
from core.microgpt_training import next_token_distribution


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
        original_weights = [parameter.data for parameter in self.trainer.params]

        snapshot = self.trainer.train_name("Emma")

        self.assertEqual(self.trainer.step, 1)
        self.assertEqual(snapshot["input_text"], "emma")
        self.assertGreater(snapshot["loss"], 0)
        self.assertTrue(
            any(parameter.data != original for parameter, original in zip(self.trainer.params, original_weights))
        )
        probabilities = next_token_distribution(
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

    def test_unsupported_name_does_not_update_model(self):
        original_weights = [parameter.data for parameter in self.trainer.params]

        with self.assertRaisesRegex(ValueError, "unsupported characters"):
            self.trainer.train_name("!")

        self.assertEqual(self.trainer.step, 0)
        self.assertEqual(
            [parameter.data for parameter in self.trainer.params],
            original_weights,
        )


if __name__ == "__main__":
    unittest.main()
