import unittest
from types import SimpleNamespace

from core.microgpt_reality_viz import (
    AsciiRenderer,
    ScaleBank,
    StateCollector,
    block_mean,
    cosine_similarity,
)


class EvolvedCollectorTests(unittest.TestCase):
    def setUp(self):
        names = [
            "wte",
            "wpe",
            "lm_head",
            "layer0.attn_wq",
            "layer0.attn_wk",
            "layer0.attn_wv",
            "layer0.attn_wo",
            "layer0.mlp_fc1",
            "layer0.mlp_fc2",
        ]
        self.state = {
            name: [
                [SimpleNamespace(data=0.5, grad=0.25) for _ in range(2)]
                for _ in range(2)
            ]
            for name in names
        }
        self.params = [
            parameter
            for matrix in self.state.values()
            for row in matrix
            for parameter in row
        ]
        self.collector = StateCollector(
            self.state,
            self.params,
            history_size=4,
            surface_size=2,
            smoothing=0.5,
        )

    @staticmethod
    def node(value, gradient=0.0):
        return SimpleNamespace(data=value, grad=gradient)

    def update(self, step, weight_value, delta_on_attention=True):
        self.collector.forward_events = []
        for position in range(2):
            activation = [
                [self.node(0.2, 0.3), self.node(-0.1, -0.2)],
                [self.node(0.4, 0.1), self.node(-0.2, -0.1)],
            ]
            qkv = [{
                key: [self.node(0.1), self.node(-0.2)]
                for key in ("q", "k", "v")
            }]
            attention_logits = [[
                [self.node(0.3), self.node(-0.1)],
                [self.node(-0.2), self.node(0.2)],
            ]]
            attention_probabilities = [[
                [self.node(0.6, 0.1), self.node(0.4, -0.1)],
                [self.node(0.3, -0.2), self.node(0.7, 0.2)],
            ]]
            self.collector.capture_forward(
                position,
                position,
                activation,
                qkv,
                [self.node(0.2), self.node(0.8)],
                attention_logits,
                attention_probabilities,
            )
            self.collector.capture_prediction(
                1, [self.node(0.25), self.node(0.75)]
            )
        self.collector.capture_backward(self.node(0.7), 0.01)
        if delta_on_attention:
            self.state["layer0.attn_wq"][0][0].data = weight_value
        count = len(self.params)
        moments_m = [0.1] * count
        moments_v = [0.01] * count
        return self.collector.finish_update(step, moments_m, moments_v)

    def test_exact_delta_acceleration_and_adam_state(self):
        first = self.update(1, 0.25)
        stats = first["group_stats"]["layer0.attn_wq"]
        self.assertAlmostEqual(stats["delta"]["rms"], 0.125)
        self.assertAlmostEqual(stats["acceleration"]["rms"], 0.125)
        self.assertEqual(stats["sign_flips"], 0)
        self.assertAlmostEqual(stats["adam_m"]["rms"], 0.1)
        self.assertAlmostEqual(stats["adam_v"]["rms"], 0.01)
        self.assertEqual(len(first["tokens"]), 2)
        self.assertEqual(len(first["last"]["attention_probabilities"][0]), 2)

        self.state["layer0.attn_wq"][0][0].data = -0.15
        second = self.update(2, -0.15)
        stats = second["group_stats"]["layer0.attn_wq"]
        self.assertAlmostEqual(stats["delta"]["rms"], 0.2)
        self.assertAlmostEqual(stats["acceleration"]["rms"], 0.075)
        self.assertEqual(stats["sign_flips"], 1)
        self.assertGreater(stats["cumulative_path"], 0)

    def test_surface_projection_and_smoothing_are_separate_from_raw_delta(self):
        self.assertEqual(block_mean([[1.0, 3.0], [5.0, 7.0]], 1), [[4.0]])
        first = self.update(1, 0.25)
        surface = first["surfaces"]["layer0.attn_wq"]
        self.assertEqual(len(surface["weight"]), 2)
        self.assertAlmostEqual(surface["delta"][0][0], -0.25)
        self.assertAlmostEqual(surface["ema_delta"][0][0], -0.125)
        self.update(2, -0.15)
        self.assertAlmostEqual(
            self.collector.latest["surfaces"]["layer0.attn_wq"]["delta"][0][0],
            -0.4,
        )
        self.assertAlmostEqual(
            self.collector.latest["surfaces"]["layer0.attn_wq"]["ema_delta"][0][0],
            -0.2625,
        )

    def test_hybrid_and_all_modes_render_observed_state(self):
        snapshot = self.update(1, 0.25)
        renderer = AsciiRenderer(
            self.collector,
            ["a", "b"],
            2,
            color=False,
            charset="ascii",
        )
        renderer._observe_scales(snapshot)
        for mode in renderer.MODES:
            renderer.mode = mode
            frame = renderer.render(snapshot)
            self.assertIn("update 1/2", frame)
            self.assertIn("pre-Adam", frame)
        renderer.mode = "hybrid"
        self.assertIn("NEURAL ORGANISM", renderer.render(snapshot))
        self.assertIn("NEURAL SPECTROGRAM", renderer.render(snapshot))

    def test_cosine_similarity_reports_direction_not_causality(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 2.0], [2.0, 4.0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [-1.0, 0.0]), -1.0)
        self.assertEqual(cosine_similarity([0.0], [1.0]), 0.0)

    def test_scale_modes_and_snapshot_history_bound(self):
        scales = ScaleBank({"matrix": 1.0}, mode="adaptive", alpha=0.5)
        scales.observe("W:matrix", 3.0)
        self.assertAlmostEqual(scales.get("W:matrix"), 2.0)
        scales.mode = "fixed"
        self.assertAlmostEqual(scales.get("W:matrix"), 1.0)

        for step in range(1, 7):
            self.update(step, 0.25)
        self.assertEqual(len(self.collector.history), 4)
        self.assertEqual(self.collector.update_count, 6)


if __name__ == "__main__":
    unittest.main()
