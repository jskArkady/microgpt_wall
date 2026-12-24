import unittest
from types import SimpleNamespace

from core.microgpt_viz import AsciiRenderer, StateCollector


class StateCollectorTests(unittest.TestCase):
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
        self.state_dict = {
            name: [
                [SimpleNamespace(data=0.5, grad=0.25) for _ in range(2)]
                for _ in range(2)
            ]
            for name in names
        }
        self.params = [
            parameter
            for matrix in self.state_dict.values()
            for row in matrix
            for parameter in row
        ]
        self.collector = StateCollector(self.state_dict, self.params, history_size=4)

    @staticmethod
    def node(data, grad=0.0):
        return SimpleNamespace(data=data, grad=grad)

    def make_snapshot(self):
        activations = [
            [self.node(0.2, 0.3), self.node(-0.1, -0.2)],
            [self.node(0.4, 0.1), self.node(-0.2, -0.1)],
        ]
        qkv = [{key: [self.node(0.1), self.node(-0.2)] for key in ("q", "k", "v")}]
        attention_logits = [[[self.node(0.3), self.node(-0.1)] for _ in range(2)]]
        attention_probabilities = [
            [[self.node(0.6, 0.1), self.node(0.4, -0.1)] for _ in range(2)]
        ]
        self.collector.capture_forward(
            1,
            0,
            activations,
            qkv,
            [self.node(0.2), self.node(0.8)],
            attention_logits,
            attention_probabilities,
        )
        self.collector.capture_prediction(
            1, [self.node(0.25), self.node(0.75)]
        )
        self.collector.capture_backward(self.node(0.7), 0.01)
        self.state_dict["layer0.attn_wq"][0][0].data = 0.25
        return self.collector.finish_update(1)

    def test_records_actual_weight_delta_gradient_activation_and_attention(self):
        snapshot = self.make_snapshot()
        sample = snapshot["weight_samples"]["layer0.attn_wq[0,0]"]
        self.assertAlmostEqual(sample["value"], 0.25)
        self.assertAlmostEqual(sample["delta"], -0.25)
        self.assertAlmostEqual(snapshot["group_stats"]["layer0.attn_wq"]["delta_rms"], 0.125)
        self.assertAlmostEqual(snapshot["group_stats"]["layer0.attn_wq"]["gradient_rms"], 0.25)
        self.assertAlmostEqual(snapshot["weight_samples"]["wte[1,0]"]["delta"], 0.0)
        self.assertAlmostEqual(snapshot["activation_gradients"][0][0], 0.3)
        self.assertAlmostEqual(snapshot["attention_gradients"][0][0][0], 0.1)
        self.assertAlmostEqual(sum(snapshot["attention_probabilities"][0][0]), 1.0)

    def test_ascii_renderer_uses_observed_snapshot(self):
        snapshot = self.make_snapshot()
        renderer = AsciiRenderer(
            self.collector,
            ["a", "b"],
            total_steps=1,
            mode="hybrid",
            color=False,
        )
        frame = renderer.render(snapshot)
        self.assertIn("W=+0.250 dW=-2.50e-01", frame)
        self.assertIn("sum=1.000", frame)
        self.assertIn("TENSOR SURFACE", frame)
        self.assertIn("BACKWARD", frame)
        self.assertEqual(renderer._density(1.0, 1.0), "@")
        self.assertEqual(renderer._density(-1.0, 1.0), "$")
        self.assertEqual(renderer._density(0.0, 1.0), ".")

    def test_controls_change_view_settings_without_touching_weights(self):
        snapshot = self.make_snapshot()
        renderer = AsciiRenderer(self.collector, ["a", "b"], 1, color=False)
        initial_weights = [parameter.data for parameter in self.params]
        renderer._handle_key("m")
        renderer._handle_key("+")
        renderer._handle_key("p")
        renderer._handle_key("z")
        self.assertEqual(renderer.mode, "topology")
        self.assertGreater(renderer.speed, 1.0)
        self.assertTrue(renderer.paused)
        self.assertEqual(renderer.surface_size, 12)
        self.assertEqual([parameter.data for parameter in self.params], initial_weights)
        self.assertEqual(snapshot["step"], 1)


if __name__ == "__main__":
    unittest.main()
