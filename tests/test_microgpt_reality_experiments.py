import math
import unittest
from types import SimpleNamespace

from core.microgpt_reality_experiments import (
    compare_model_inputs,
    render_input_comparison,
)


class Value:
    def __init__(self, data):
        self.data = data


def fake_gpt(token_id, position, keys, values, observer=None):
    keys[0].append(position)
    values[0].append(position)
    shift = float(token_id) + position * 0.1
    stages = [[Value(shift + stage * 0.1 + feature * 0.01) for feature in range(3)] for stage in range(6)]
    qkv = [{name: [Value(shift + feature * 0.02) for feature in range(3)] for name in ("q", "k", "v")}]
    context = position + 1
    attention_logits = [[[Value((token_id + 1) * (index + 1) * 0.05) for index in range(context)] for _ in range(2)]]
    attention = []
    for head in range(2):
        raw = [math.exp((token_id + head + 1) * (index + 1) * 0.05) for index in range(context)]
        total = sum(raw)
        attention.append([Value(value / total) for value in raw])
    if observer is not None:
        observer.capture_forward(token_id, position, stages, qkv, [Value(shift), Value(-shift), Value(0.1)], attention_logits, [attention])
    return [Value(shift), Value(-shift), Value(0.1)]


def fake_softmax(logits):
    values = [math.exp(value.data) for value in logits]
    total = sum(values)
    return [Value(value / total) for value in values]


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.parameters = [SimpleNamespace(data=0.1), SimpleNamespace(data=-0.2)]
        self.token_chars = ["a", "b"]

    def compare(self, input_a, input_b):
        return compare_model_inputs(
            input_a,
            input_b,
            self.parameters,
            self.token_chars,
            bos=2,
            block_size=8,
            n_layer=1,
            gpt=fake_gpt,
            softmax=fake_softmax,
        )

    def test_same_input_reproduces_zero_delta_and_preserves_weights(self):
        report, trace_a, trace_b = self.compare("abba", "abba")
        self.assertTrue(report["model_weights_unchanged"])
        self.assertEqual(report["comparison"]["logit_delta_rms_b_minus_a"], 0.0)
        self.assertTrue(all(item["delta_rms_b_minus_a"] == 0.0 for item in report["comparison"]["activation_stages"]))
        self.assertTrue(all(item["mean_absolute_probability_delta"] == 0.0 for item in report["comparison"]["attention_heads"]))
        self.assertEqual(trace_a, trace_b)
        self.assertNotIn("raw_input", report["input_a"])

    def test_changed_input_changes_observed_activations_attention_and_logits(self):
        report, _, _ = self.compare("aaaa", "bbbb")
        comparison = report["comparison"]
        self.assertGreater(comparison["activation_stages"][0]["delta_rms_b_minus_a"], 0)
        self.assertGreater(comparison["attention_heads"][0]["mean_absolute_probability_delta"], 0)
        self.assertGreater(comparison["logit_delta_rms_b_minus_a"], 0)
        self.assertIn("not a causal explanation", comparison["interpretation"])

    def test_unknown_token_fails_without_mutating_model(self):
        original = [parameter.data for parameter in self.parameters]
        with self.assertRaisesRegex(ValueError, "outside this model vocabulary"):
            self.compare("a?", "ab")
        self.assertEqual([parameter.data for parameter in self.parameters], original)

    def test_report_is_rendered_in_memory(self):
        report, trace_a, trace_b = self.compare("a", "b")
        frame = render_input_comparison(report, trace_a, trace_b)
        self.assertIn("same checkpoint", frame)
        self.assertIn("logit delta RMS", frame)


if __name__ == "__main__":
    unittest.main()
