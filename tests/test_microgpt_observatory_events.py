import json
from pathlib import Path
import tempfile
import unittest

from core.microgpt_observatory_events import EventEngine, robust_location_scale


def snapshot(step, delta=0.1, gradient=0.2, flips=0, activation=0.4, entropy=1.0, alignment=0.0, sparse=False):
    stats = {
        "weight": {"rms": 0.5, "abs_p90": 0.6},
        "delta": {"rms": delta, "mean": delta},
        "acceleration": {"rms": 0.0},
        "gradient": {"rms": gradient, "abs_p90": gradient},
        "adam_m": {"rms": 0.1},
        "adam_v": {"rms": 0.01},
        "sign_flips": flips,
        "parameter_count": 100,
    }
    activation_values = [0.0, activation] if sparse else [activation, activation]
    token = {
        "token_id": 0,
        "stage_values": [activation_values[:] for _ in range(6)],
        "attention_entropies": [[entropy, entropy]],
    }
    last = {
        **token,
        "attention_entropies": [[entropy, entropy]],
    }
    return {
        "step": step,
        "update_count": step,
        "loss": 1.0,
        "group_stats": {"layer0.attn_wq": stats},
        "tokens": [token],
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
        events = engine.observe(snapshot(6, activation=2.0, entropy=0.05, alignment=0.95, sparse=True))
        kinds = {event["kind"] for event in events}
        self.assertIn("activation_shift", kinds)
        self.assertIn("activation_sparsity_shift", kinds)
        self.assertIn("attention_distribution_shift", kinds)
        self.assertIn("update_direction_alignment", kinds)
        self.assertTrue(all("not a causal diagnosis" in event["classification"] for event in events))
        sparsity_event = next(event for event in events if event["kind"] == "activation_sparsity_shift")
        self.assertLessEqual(abs(sparsity_event["robust_score"]), 10.0)

    def test_events_stay_in_memory_and_external_jsonl_replay_preserves_source_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            engine = EventEngine(window=8, warmup=4, threshold=4.0)
            for step in range(1, 6):
                engine.observe(snapshot(step))
            events = engine.observe(snapshot(6, delta=0.5))
            self.assertTrue(events)
            self.assertEqual(list(Path(directory).iterdir()), [])
            path.write_text("\n".join(json.dumps(event) for event in events) + "\n", encoding="utf-8")
            replay = EventEngine.from_jsonl(str(path))
            self.assertEqual(replay.events[-1]["event_id"], events[-1]["event_id"])
            self.assertIn("source", replay.events[-1])

    def test_non_finite_stats_create_integrity_event(self):
        engine = EventEngine(window=8, warmup=4)
        bad = snapshot(1)
        bad["group_stats"]["layer0.attn_wq"]["gradient"]["rms"] = float("nan")
        events = engine.observe(bad)
        invalid = next(event for event in events if event["kind"] == "non_finite_observation")
        self.assertEqual(invalid["direction"], "invalid")
        self.assertEqual(invalid["metric"], "gradient.rms")

    def test_mad_baseline_is_robust_to_single_outlier(self):
        median, scale = robust_location_scale([1.0, 1.0, 1.0, 1.0, 1000.0])
        self.assertEqual(median, 1.0)
        self.assertEqual(scale, 0.0)


if __name__ == "__main__":
    unittest.main()
