"""Checks the record of an update against the model it was taken from."""

import math
from pathlib import Path
import random
import unittest

from core.microgpt_collector import StateCollector, cosine_similarity
from core.microgpt_training import create_model, train_model


ROOT = Path(__file__).resolve().parents[1]


def values_of(model, field="data"):
    return {
        name: [[getattr(parameter, field) for parameter in row] for row in matrix]
        for name, matrix in model.state_dict.items()
    }


class GradientSpy(StateCollector):
    """Keeps the gradients as they are right after the backward pass, before Adam clears them."""

    def capture_backward(self, loss, learning_rate):
        self.gradients_at_backward = {
            name: [[parameter.grad for parameter in row] for row in matrix]
            for name, matrix in self.state_dict.items()
        }
        super().capture_backward(loss, learning_rate)


class CollectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _, cls.token_chars = create_model(ROOT / "input.txt", random.Random(42))
        cls.collector = GradientSpy(cls.model.state_dict)
        cls.weights = [values_of(cls.model)]
        cls.snapshots, cls.tensors = [], []

        def record(step, loss, snapshot, observer):
            cls.weights.append(values_of(cls.model))
            cls.snapshots.append(snapshot)
            cls.tensors.append({**observer.latest_tensors, "spied": observer.gradients_at_backward})

        train_model(
            cls.model, ["emma", "mia", "bo"], cls.token_chars, len(cls.token_chars), 3,
            observer=cls.collector, on_update=record,
        )

    def test_weights_before_and_after_are_those_of_the_model(self):
        for index, tensors in enumerate(self.tensors):
            # Not assertEqual: printing the difference of whole matrices takes minutes.
            self.assertTrue(tensors["before"] == self.weights[index])
            self.assertTrue(tensors["after"] == self.weights[index + 1])
            self.assertTrue(tensors["gradient"] == tensors["spied"])

    def test_statistics_match_an_independent_calculation(self):
        for snapshot, tensors in zip(self.snapshots, self.tensors, strict=True):
            for name, stats in snapshot["group_stats"].items():
                pairs = [
                    (old, new, slope)
                    for rows in zip(tensors["before"][name], tensors["after"][name], tensors["gradient"][name])
                    for old, new, slope in zip(*rows)
                ]
                count = len(pairs)
                self.assertEqual(stats["parameter_count"], count)
                self.assertAlmostEqual(
                    stats["delta"]["rms"], math.sqrt(math.fsum((new - old) ** 2 for old, new, _ in pairs) / count), places=15
                )
                self.assertAlmostEqual(
                    stats["gradient"]["rms"], math.sqrt(math.fsum(slope**2 for *_, slope in pairs) / count), places=15
                )
                self.assertEqual(
                    stats["sign_flips"], sum(math.copysign(1, old) != math.copysign(1, new) for old, new, _ in pairs)
                )
        self.assertGreater(sum(stats["sign_flips"] for stats in self.snapshots[0]["group_stats"].values()), 0)

    def test_letters_are_recorded_in_order_with_their_own_values(self):
        bos = len(self.token_chars)
        for name, snapshot in zip(("emma", "mia", "bo"), self.snapshots, strict=True):
            ids = [bos, *map(self.token_chars.index, name), bos]
            tokens = snapshot["tokens"]
            self.assertEqual([token["token_id"] for token in tokens], ids[:-1])
            self.assertEqual([token["target_id"] for token in tokens], ids[1:])
            self.assertIs(snapshot["last"], tokens[-1])
            loss = 0.0
            for position, token in enumerate(tokens):
                self.assertEqual(token["position"], position)
                self.assertEqual([len(stage) for stage in token["stage_values"]], [16, 16, 16, 16, 64, 16])
                self.assertEqual([len(stage) for stage in token["stage_gradients"]], [16, 16, 16, 16, 64, 16])
                self.assertEqual(token["target_probability"], token["probabilities"][ids[position + 1]])
                self.assertEqual(token["confidence"], max(token["probabilities"]))
                self.assertAlmostEqual(sum(token["probabilities"]), 1.0)
                for head, spread in zip(token["attention_probabilities"][0], token["attention_entropies"][0], strict=True):
                    self.assertEqual(len(head), position + 1)
                    self.assertAlmostEqual(sum(head), 1.0)
                    self.assertAlmostEqual(spread, -sum(share * math.log(share) for share in head))
                loss -= math.log(token["target_probability"]) / len(tokens)
            self.assertAlmostEqual(snapshot["loss"], loss)

    def test_cosine_similarity(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 2.0], [2.0, 4.0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [-1.0, 0.0]), -1.0)
        self.assertEqual(cosine_similarity([0.0], [1.0]), 0.0)

    def test_an_interrupted_update_leaves_nothing_in_the_next_record(self):
        model, _, token_chars = create_model(ROOT / "input.txt", random.Random(1))
        collector = StateCollector(model.state_dict)
        model.gpt(len(token_chars), 0, [[]], [[]], observer=collector)
        train_model(model, ["bo"], token_chars, len(token_chars), 1, observer=collector)
        self.assertEqual(len(collector.latest["tokens"]), 3)


if __name__ == "__main__":
    unittest.main()
