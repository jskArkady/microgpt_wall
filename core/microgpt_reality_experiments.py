"""Controlled, read-only input experiments for the frozen trained microGPT model."""

import hashlib
import math
import struct


def model_checksum(params):
    digest = hashlib.sha256()
    for parameter in params:
        digest.update(struct.pack("!d", float(parameter.data)))
    return digest.hexdigest()


def _rms(values):
    if not values:
        return 0.0
    return math.sqrt(sum(value * value for value in values) / len(values))


def _cosine(left, right):
    if not left or len(left) != len(right):
        return 0.0
    norm = math.sqrt(sum(value * value for value in left) * sum(value * value for value in right))
    if norm == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / norm


def _entropy(probabilities):
    return -sum(value * math.log(max(value, 1e-12)) for value in probabilities)


class ForwardTrace:
    """Observer hook that copies forward values only and drops autograd references."""

    def __init__(self):
        self.events = []

    def capture_forward(self, token_id, position, activation_stages, qkv_stages, logits, attention_logits, attention_probabilities):
        self.events.append({
            "position": position,
            "token_id": token_id,
            "stage_values": [[node.data for node in stage] for stage in activation_stages],
            "qkv_values": [
                {name: [node.data for node in vector] for name, vector in layer.items()}
                for layer in qkv_stages
            ],
            "logits": [node.data for node in logits],
            "attention_logits": [
                [[node.data for node in head] for head in layer]
                for layer in attention_logits
            ],
            "attention_probabilities": [
                [[node.data for node in head] for head in layer]
                for layer in attention_probabilities
            ],
            "target_id": None,
            "probabilities": [],
        })

    def capture_prediction(self, target_id, probabilities):
        if self.events:
            self.events[-1]["target_id"] = target_id
            self.events[-1]["probabilities"] = [node.data for node in probabilities]


def observe_input(text, token_chars, bos, block_size, n_layer, gpt, softmax):
    unknown = sorted(set(text) - set(token_chars))
    if unknown:
        raise ValueError(f"input contains characters outside this model vocabulary: {unknown!r}")
    tokens = [bos] + [token_chars.index(character) for character in text] + [bos]
    count = min(block_size, len(tokens) - 1)
    keys = [[] for _ in range(n_layer)]
    values = [[] for _ in range(n_layer)]
    trace = ForwardTrace()
    for position in range(count):
        token_id, target_id = tokens[position], tokens[position + 1]
        logits = gpt(token_id, position, keys, values, observer=trace)
        probabilities = softmax(logits)
        trace.capture_prediction(target_id, probabilities)
    return {
        "input_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "input_length": len(text),
        "observed_positions": count,
        "token_ids": tokens[: count + 1],
        "events": trace.events,
    }


def _aligned_values(left_trace, right_trace, key, stage=None):
    count = min(len(left_trace["events"]), len(right_trace["events"]))
    left_values, right_values = [], []
    for position in range(count):
        left_event, right_event = left_trace["events"][position], right_trace["events"][position]
        if stage is None:
            left_vector, right_vector = left_event[key], right_event[key]
        else:
            if stage >= len(left_event[key]) or stage >= len(right_event[key]):
                continue
            left_vector, right_vector = left_event[key][stage], right_event[key][stage]
        size = min(len(left_vector), len(right_vector))
        left_values.extend(left_vector[:size])
        right_values.extend(right_vector[:size])
    return left_values, right_values


def compare_traces(left_trace, right_trace):
    left_events, right_events = left_trace["events"], right_trace["events"]
    shared_positions = min(len(left_events), len(right_events))
    stage_count = min(
        len(left_events[0]["stage_values"]) if left_events else 0,
        len(right_events[0]["stage_values"]) if right_events else 0,
    )
    stages = []
    for stage in range(stage_count):
        left_values, right_values = _aligned_values(left_trace, right_trace, "stage_values", stage)
        differences = [right - left for left, right in zip(left_values, right_values)]
        stages.append({
            "stage": stage,
            "elements_compared": len(differences),
            "rms_a": _rms(left_values),
            "rms_b": _rms(right_values),
            "delta_rms_b_minus_a": _rms(differences),
            "mean_delta_b_minus_a": sum(differences) / len(differences) if differences else 0.0,
            "cosine_similarity": _cosine(left_values, right_values),
        })

    attention = []
    if left_events and right_events:
        layer_count = min(len(left_events[0]["attention_probabilities"]), len(right_events[0]["attention_probabilities"]))
        for layer in range(layer_count):
            head_count = min(
                len(left_events[0]["attention_probabilities"][layer]),
                len(right_events[0]["attention_probabilities"][layer]),
            )
            for head in range(head_count):
                a_values, b_values = [], []
                entropy_a, entropy_b = [], []
                for position in range(shared_positions):
                    a = left_events[position]["attention_probabilities"][layer][head]
                    b = right_events[position]["attention_probabilities"][layer][head]
                    size = min(len(a), len(b))
                    a_values.extend(a[:size])
                    b_values.extend(b[:size])
                    entropy_a.append(_entropy(a))
                    entropy_b.append(_entropy(b))
                differences = [b - a for a, b in zip(a_values, b_values)]
                attention.append({
                    "layer": layer,
                    "head": head,
                    "positions_compared": shared_positions,
                    "probability_cells_compared": len(differences),
                    "mean_absolute_probability_delta": sum(abs(value) for value in differences) / len(differences) if differences else 0.0,
                    "entropy_a_mean_nats": sum(entropy_a) / len(entropy_a) if entropy_a else 0.0,
                    "entropy_b_mean_nats": sum(entropy_b) / len(entropy_b) if entropy_b else 0.0,
                    "entropy_delta_b_minus_a_nats": (sum(entropy_b) / len(entropy_b) - sum(entropy_a) / len(entropy_a)) if entropy_a and entropy_b else 0.0,
                })

    logits_a, logits_b = _aligned_values(left_trace, right_trace, "logits")
    logit_differences = [b - a for a, b in zip(logits_a, logits_b)]
    prediction_matches = sum(
        max(a["probabilities"], default=0.0) == max(b["probabilities"], default=0.0)
        and max(range(len(a["probabilities"])), key=a["probabilities"].__getitem__)
        == max(range(len(b["probabilities"])), key=b["probabilities"].__getitem__)
        for a, b in zip(left_events[:shared_positions], right_events[:shared_positions])
    )
    return {
        "shared_positions": shared_positions,
        "unmatched_positions_a": max(0, len(left_events) - shared_positions),
        "unmatched_positions_b": max(0, len(right_events) - shared_positions),
        "prediction_argmax_matches": prediction_matches,
        "prediction_positions_compared": shared_positions,
        "logit_delta_rms_b_minus_a": _rms(logit_differences),
        "activation_stages": stages,
        "attention_heads": attention,
        "interpretation": "controlled same-weight input comparison; observed representation differences are descriptive, not a causal explanation",
    }


def compare_model_inputs(input_a, input_b, params, token_chars, bos, block_size, n_layer, gpt, softmax):
    before = model_checksum(params)
    trace_a = observe_input(input_a, token_chars, bos, block_size, n_layer, gpt, softmax)
    trace_b = observe_input(input_b, token_chars, bos, block_size, n_layer, gpt, softmax)
    after = model_checksum(params)
    if before != after:
        raise RuntimeError("read-only input experiment changed model weights")
    report = {
        "schema_version": 1,
        "experiment_type": "same_checkpoint_input_comparison",
        "checkpoint_sha256": before,
        "model_weights_unchanged": True,
        "input_a": {key: trace_a[key] for key in ("input_sha256", "input_length", "observed_positions", "token_ids")},
        "input_b": {key: trace_b[key] for key in ("input_sha256", "input_length", "observed_positions", "token_ids")},
        "comparison": compare_traces(trace_a, trace_b),
        "limitations": [
            "only overlapping positions and feature dimensions are compared",
            "attention comparisons are aligned by position and head",
            "input strings are represented by SHA-256 and token IDs; raw strings are not written",
            "observations do not establish causal feature attribution",
        ],
    }
    return report, trace_a, trace_b


def _glyph(value, scale):
    if abs(value) <= scale * 0.02:
        return "."
    glyphs = ".:-=+*#%@"
    negative = "vV^~!;,:."
    index = min(len(glyphs) - 1, int(abs(value) / max(scale, 1e-12) * (len(glyphs) - 1)))
    return glyphs[index] if value >= 0 else negative[index]


def render_input_comparison(report, trace_a, trace_b):
    comparison = report["comparison"]
    lines = [
        "NEURAL REALITY LAB | CONTROLLED INPUT EXPERIMENT",
        f"same checkpoint sha256={report['checkpoint_sha256'][:16]} weights unchanged={report['model_weights_unchanged']}",
        f"A sha256={report['input_a']['input_sha256'][:12]} length={report['input_a']['input_length']} observed={report['input_a']['observed_positions']}",
        f"B sha256={report['input_b']['input_sha256'][:12]} length={report['input_b']['input_length']} observed={report['input_b']['observed_positions']}",
        "positions are aligned by index; feature channels keep model index order (not a learned spatial adjacency)",
        "stage |       A activation glyphs       |       B activation glyphs       |       B-A signed difference",
    ]
    stage_names = ("embed", "attn-in", "attn-out", "mlp-in", "mlp-relu", "mlp-out")
    for stage in comparison["activation_stages"]:
        index = stage["stage"]
        shared = min(len(trace_a["events"]), len(trace_b["events"]))
        if shared == 0:
            continue
        left = trace_a["events"][shared - 1]["stage_values"][index]
        right = trace_b["events"][shared - 1]["stage_values"][index]
        width = min(len(left), len(right), 24)
        diffs = [right[channel] - left[channel] for channel in range(width)]
        scale = max((abs(value) for value in diffs), default=1e-9)
        a_scale = max((abs(value) for value in left[:width]), default=1e-9)
        b_scale = max((abs(value) for value in right[:width]), default=1e-9)
        glyphs_a = "".join(_glyph(value, a_scale) for value in left[:width])
        glyphs_b = "".join(_glyph(value, b_scale) for value in right[:width])
        glyphs_delta = "".join(_glyph(value, scale) for value in diffs)
        label = stage_names[index] if index < len(stage_names) else f"stage-{index}"
        lines.append(f"{label:>8} | {glyphs_a:<30} | {glyphs_b:<30} | {glyphs_delta}")
    lines.append(f"logit delta RMS={comparison['logit_delta_rms_b_minus_a']:.6e}; prediction argmax matches={comparison['prediction_argmax_matches']}/{comparison['prediction_positions_compared']}")
    for item in comparison["attention_heads"]:
        lines.append(
            f"attention L{item['layer']}H{item['head']}: mean |dP|={item['mean_absolute_probability_delta']:.3e} "
            f"entropy A/B={item['entropy_a_mean_nats']:.4f}/{item['entropy_b_mean_nats']:.4f} nats"
        )
    lines.append(comparison["interpretation"])
    return "\n".join(lines)


