from pathlib import Path
import random
import unittest
from unittest.mock import patch

from core.microgpt_collector import StateCollector
from core.microgpt_events import EventEngine, robust_location_scale
from core.microgpt_training import create_model, train_model


ROOT = Path(__file__).resolve().parents[1]


def snapshot(step, delta=0.1, gradient=0.2, flips=0, activation=0.4, entropy=0.6, alignment=0.0, sparse=False):
    stats = {
        "delta": {"rms": delta},
        "gradient": {"rms": gradient},
        "sign_flips": flips,
        "parameter_count": 100,
    }
    activation_values = [0.0, activation] if sparse else [activation, activation]
    token = {
        "token_id": 0,
        "stage_values": [activation_values[:] for _ in range(6)],
        "attention_entropies": [[entropy, entropy]],
    }
    first = {**token, "attention_entropies": [[0.0, 0.0]]}
    last = {
        **token,
        "attention_entropies": [[entropy, entropy]],
    }
    return {
        "step": step,
        "loss": 1.0,
        "group_stats": {"layer0.attn_wq": stats},
        "tokens": [first, token],
        "last": last,
        "layer_update_cosines": {"L0 Q:K": alignment},
    }


class EventEngineTests(unittest.TestCase):
    def test_baseline_excludes_current_spike_and_cooldown_deduplicates(self):
        engine = EventEngine(window=8, warmup=4, threshold=5.0, cooldown=2)
        for step in range(1, 6):
            self.assertEqual(engine.observe(snapshot(step)), [])

        events = engine.observe(snapshot(6, delta=0.5))
        delta_event = next(event for event in events if event["kind"] == "weight_delta_spike")
        self.assertEqual(delta_event["baseline_samples"], 5)
        self.assertAlmostEqual(delta_event["baseline_median"], 0.1)
        self.assertGreaterEqual(abs(delta_event["robust_score"]), 5.0)
        self.assertEqual(engine.observe(snapshot(7, delta=0.5)), [])

        repeated = engine.observe(snapshot(9, delta=0.5))
        self.assertTrue(any(event["kind"] == "weight_delta_spike" for event in repeated))

    def test_activation_attention_and_alignment_events_are_labeled_candidates(self):
        engine = EventEngine(window=8, warmup=4, threshold=4.0, cooldown=0)
        for step in range(1, 6):
            engine.observe(snapshot(step))
        events = engine.observe(snapshot(6, gradient=0.02, activation=2.0, entropy=0.05, alignment=0.95, sparse=True))
        kinds = {event["kind"] for event in events}
        self.assertIn("gradient_drop", kinds)
        self.assertIn("activation_shift", kinds)
        self.assertIn("activation_sparsity_shift", kinds)
        self.assertIn("attention_distribution_shift", kinds)
        self.assertIn("update_direction_alignment", kinds)
        self.assertTrue(all("not a causal diagnosis" in event["classification"] for event in events))
        self.assertEqual(engine.recent(1)[0]["severity"], max(event["severity"] for event in events))
        sparsity_event = next(event for event in events if event["kind"] == "activation_sparsity_shift")
        self.assertLessEqual(abs(sparsity_event["robust_score"]), 10.0)

    @patch("core.microgpt_training.LEARNING_RATE", 0.0)
    def test_a_longer_name_alone_is_not_an_attention_event(self):
        # The weights never move, so attention cannot change: only the last name is longer.
        model, _, token_chars = create_model(ROOT / "input.txt", random.Random(42))
        collector, engine = StateCollector(model.state_dict), EventEngine()
        for name in ["emma"] * 9 + ["christopher"]:
            train_model(model, [name], token_chars, len(token_chars), 1, observer=collector, decay_steps=0)
            events = engine.observe(collector.latest)
        self.assertEqual([event["kind"] for event in events if "attention" in event["kind"]], [])

    def test_mad_baseline_is_robust_to_single_outlier(self):
        median, scale = robust_location_scale([1.0, 1.0, 1.0, 1.0, 1000.0])
        self.assertEqual(median, 1.0)
        self.assertEqual(scale, 0.0)


if __name__ == "__main__":
    unittest.main()
