import unittest
from types import SimpleNamespace

from core.microgpt_observatory_events import EventEngine
from core.microgpt_reality_viz import NeuralObservatoryRenderer, StateCollector


def node(value, gradient=0.0):
    return SimpleNamespace(data=value, grad=gradient)


def make_model_snapshot():
    names = [
        "wte", "wpe", "lm_head", "layer0.attn_wq", "layer0.attn_wk",
        "layer0.attn_wv", "layer0.attn_wo", "layer0.mlp_fc1", "layer0.mlp_fc2",
    ]
    state = {name: [[node(0.2) for _ in range(2)] for _ in range(2)] for name in names}
    state["wte"] = [[node(0.2) for _ in range(2)] for _ in range(2)]
    state["wpe"] = [[node(0.2) for _ in range(2)] for _ in range(2)]
    state["lm_head"] = [[node(0.2) for _ in range(2)], [node(-0.2) for _ in range(2)]]
    state["layer0.mlp_fc1"] = [[node(0.1) for _ in range(4)] for _ in range(4)]
    state["layer0.mlp_fc2"] = [[node(0.1) for _ in range(4)] for _ in range(2)]
    params = [parameter for matrix in state.values() for row in matrix for parameter in row]
    collector = StateCollector(state, params, history_size=8, surface_size=4)
    for position in range(2):
        stages = [[node(0.1), node(-0.1)], [node(0.1), node(-0.1)],
                  [node(0.1), node(-0.1)], [node(0.1)] * 4,
                  [node(0.1)] * 4, [node(0.1), node(-0.1)]]
        qkv = [{key: [node(0.1), node(-0.1)] for key in ("q", "k", "v")}]
        attention_logits = [[[node(0.2), node(-0.2)]]]
        attention = [[[node(0.6, 0.1), node(0.4, -0.1)]]]
        collector.capture_forward(position, position, stages, qkv, [node(0.1), node(0.2)], attention_logits, attention)
        collector.capture_prediction(1, [node(0.4), node(0.6)])
    collector.capture_backward(node(0.7), 0.01)
    state["layer0.attn_wq"][0][0].data += 0.05
    count = len(params)
    snapshot = collector.finish_update(1, [0.01] * count, [0.001] * count)
    return collector, params, snapshot


class ObservatoryRendererTests(unittest.TestCase):
    def test_selected_event_inspector_traces_to_real_update_and_tensor_stats(self):
        collector, params, snapshot = make_model_snapshot()
        engine = EventEngine(window=4, warmup=3)
        event = {
            "event_id": "EV-000001",
            "step": 1,
            "kind": "weight_delta_spike",
            "layer": 0,
            "tensor": "layer0.attn_wq",
            "metric": "delta_rms:layer0.attn_wq",
            "value": snapshot["group_stats"]["layer0.attn_wq"]["delta"]["rms"],
            "baseline_median": 0.0,
            "baseline_mad_scale": 1e-9,
            "baseline_samples": 3,
            "robust_score": 8.0,
            "threshold": 5.0,
            "direction": "up",
            "source": "post-Adam |current W - previous W| RMS",
            "classification": "observed candidate; not a causal diagnosis",
        }
        engine.events.append(event)
        renderer = NeuralObservatoryRenderer(
            collector,
            ["a", "b"],
            2,
            event_engine=engine,
            color=False,
            reduced_motion=True,
        )
        renderer.selected_event_id = event["event_id"]
        frame = renderer._render_space(snapshot)
        self.assertIn("OBSERVED EVENT EV-000001", frame)
        self.assertIn("SELECTED EV-000001", frame)
        self.assertIn("sampled scalar", frame)
        self.assertIn("baseline median=0.0", frame)
        self.assertEqual(renderer._source_snapshot(event)["step"], 1)

    def test_observer_controls_are_read_only_and_event_overlay_toggle_works(self):
        collector, params, snapshot = make_model_snapshot()
        engine = EventEngine(window=4, warmup=3)
        renderer = NeuralObservatoryRenderer(
            collector,
            ["a", "b"],
            2,
            event_engine=engine,
            color=False,
            reduced_motion=True,
        )
        weights = [parameter.data for parameter in params]
        renderer._handle_key("d")
        renderer._handle_key("f")
        renderer._handle_key("e")
        renderer._handle_key("i")
        self.assertEqual(renderer.projection, "orthographic")
        self.assertFalse(renderer.event_overlay)
        self.assertFalse(renderer.inspect_open)
        self.assertEqual([parameter.data for parameter in params], weights)

    def test_attention_and_activation_events_resolve_their_recorded_payloads(self):
        collector, params, snapshot = make_model_snapshot()
        engine = EventEngine(window=4, warmup=3)
        renderer = NeuralObservatoryRenderer(
            collector,
            ["a", "b"],
            2,
            event_engine=engine,
            color=False,
            reduced_motion=True,
        )
        attention = renderer._tensor_summary(
            snapshot,
            "attention head 0",
            {"layer": 0},
        )
        activation = renderer._tensor_summary(
            snapshot,
            "activation stage 4",
            {"layer": 0},
        )
        self.assertTrue(any("entropy=" in line for line in attention))
        self.assertTrue(any("dLoss/dP" in line for line in attention))
        self.assertTrue(any("sparsity" in line for line in activation))
        self.assertTrue(any("G-rms" in line for line in activation))


if __name__ == "__main__":
    unittest.main()
