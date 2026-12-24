"""Data collection and adaptive ASCII rendering for the evolved microGPT copy."""

from collections import deque
import math
import resource
import select
import shutil
import sys
import time
from core.microgpt_observatory_events import EventEngine

try:
    import termios
    import tty
except ImportError:
    termios = None
    tty = None


def percentile(values, fraction):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * fraction)
    return ordered[index]


def vector_stats(values):
    if not values:
        return {
            "mean": 0.0,
            "std": 0.0,
            "rms": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p10": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "abs_p90": 0.0,
            "positive_fraction": 0.0,
            "near_zero_fraction": 0.0,
        }
    count = len(values)
    mean = sum(values) / count
    variance = sum((value - mean) ** 2 for value in values) / count
    absolute = [abs(value) for value in values]
    return {
        "mean": mean,
        "std": math.sqrt(variance),
        "rms": math.sqrt(sum(value * value for value in values) / count),
        "min": min(values),
        "max": max(values),
        "p10": percentile(values, 0.10),
        "p50": percentile(values, 0.50),
        "p90": percentile(values, 0.90),
        "abs_p90": percentile(absolute, 0.90),
        "positive_fraction": sum(value > 0 for value in values) / count,
        "near_zero_fraction": sum(abs(value) < 1e-6 for value in values) / count,
    }


def block_mean(matrix, size):
    if not matrix or not matrix[0]:
        return []
    row_count, column_count = len(matrix), len(matrix[0])
    rows = min(size, row_count)
    columns = min(size, column_count)
    result = []
    for row_index in range(rows):
        row_start = row_index * row_count // rows
        row_end = max(row_start + 1, (row_index + 1) * row_count // rows)
        output_row = []
        for column_index in range(columns):
            column_start = column_index * column_count // columns
            column_end = max(column_start + 1, (column_index + 1) * column_count // columns)
            block = [
                matrix[row][column]
                for row in range(row_start, row_end)
                for column in range(column_start, column_end)
            ]
            output_row.append(sum(block) / len(block))
        result.append(output_row)
    return result


def cosine_similarity(left, right):
    if len(left) != len(right) or not left:
        return 0.0
    denominator = math.sqrt(sum(value * value for value in left) * sum(value * value for value in right))
    if denominator == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / denominator


class StateCollector:
    """Collect actual per-token activations and per-update parameter state."""

    def __init__(self, state_dict, params, layer=0, history_size=96, surface_size=8, smoothing=0.3):
        self.state_dict = state_dict
        self.params = params
        self.layer = layer
        self.surface_size = surface_size
        self.smoothing = smoothing
        self.groups = {
            name: [parameter for row in matrix for parameter in row]
            for name, matrix in state_dict.items()
        }
        self.group_slices = {}
        cursor = 0
        for name, group in self.groups.items():
            self.group_slices[name] = (cursor, cursor + len(group))
            cursor += len(group)
        self.previous_weights = {
            name: [parameter.data for parameter in group]
            for name, group in self.groups.items()
        }
        self.previous_deltas = {name: [0.0] * len(group) for name, group in self.groups.items()}
        self.cumulative_path = {name: 0.0 for name in self.groups}
        self.ema_surface_deltas = {}
        self.initial_scales = {
            name: max(percentile([abs(parameter.data) for parameter in group], 0.90), 1e-9)
            for name, group in self.groups.items()
        }
        self.history = deque(maxlen=history_size)
        self.forward_events = []
        self.pending_backward = None
        self.latest = None
        self.latest_tensors = None
        self.update_count = 0

    def capture_forward(self, token_id, position, activation_stages, qkv_stages, logits, attention_logits, attention_probabilities):
        self.forward_events.append({
            "token_id": token_id,
            "position": position,
            "activation_stages": activation_stages,
            "qkv_stages": qkv_stages,
            "logits": logits,
            "attention_logits": attention_logits,
            "attention_probabilities": attention_probabilities,
            "prediction": None,
        })

    def capture_prediction(self, target_id, probabilities):
        if self.forward_events:
            self.forward_events[-1]["target_id"] = target_id
            self.forward_events[-1]["prediction"] = probabilities

    @staticmethod
    def _entropy(probabilities):
        return -sum(value * math.log(max(value, 1e-12)) for value in probabilities)

    def capture_backward(self, loss, learning_rate):
        if not self.forward_events:
            return
        token_trace = []
        for event in self.forward_events:
            stages = event["activation_stages"]
            stage_values = [[node.data for node in stage] for stage in stages]
            stage_gradients = [[node.grad for node in stage] for stage in stages]
            attention_logits = [
                [[node.data for node in head] for head in layer]
                for layer in event["attention_logits"]
            ]
            attention_probabilities = [
                [[node.data for node in head] for head in layer]
                for layer in event["attention_probabilities"]
            ]
            attention_gradients = [
                [[node.grad for node in head] for head in layer]
                for layer in event["attention_probabilities"]
            ]
            entropies = [
                [self._entropy(head) for head in layer]
                for layer in attention_probabilities
            ]
            probabilities = [node.data for node in event["prediction"]] if event["prediction"] else []
            predicted_id = max(range(len(probabilities)), key=probabilities.__getitem__) if probabilities else 0
            token_trace.append({
                "position": event["position"],
                "token_id": event["token_id"],
                "target_id": event.get("target_id"),
                "predicted_id": predicted_id,
                "confidence": probabilities[predicted_id] if probabilities else 0.0,
                "target_probability": probabilities[event["target_id"]] if probabilities and event.get("target_id") is not None else 0.0,
                "stage_values": stage_values,
                "stage_gradients": stage_gradients,
                "attention_entropies": entropies,
                "attention_peaks": [
                    [max(head, default=0.0) for head in layer]
                    for layer in attention_probabilities
                ],
                "attention_probabilities": attention_probabilities,
                "qkv_values": [
                    {key: [node.data for node in vector] for key, vector in stage.items()}
                    for stage in event["qkv_stages"]
                ],
                "logits": [node.data for node in event["logits"]],
                "probabilities": probabilities,
            })

        last_event = self.forward_events[-1]
        last_trace = token_trace[-1]
        group_gradients = {
            name: [parameter.grad for parameter in group]
            for name, group in self.groups.items()
        }
        self.pending_backward = {
            "loss": loss.data,
            "learning_rate": learning_rate,
            "group_gradients": group_gradients,
            "group_gradient_stats": {name: vector_stats(values) for name, values in group_gradients.items()},
            "tokens": token_trace,
            "last": {
                **last_trace,
                "qkv_values": [
                    {key: [node.data for node in vector] for key, vector in stage.items()}
                    for stage in last_event["qkv_stages"]
                ],
                "qkv_gradients": [
                    {key: [node.grad for node in vector] for key, vector in stage.items()}
                    for stage in last_event["qkv_stages"]
                ],
                "attention_logits": [
                    [[node.data for node in head] for head in layer]
                    for layer in last_event["attention_logits"]
                ],
                "attention_probabilities": [
                    [[node.data for node in head] for head in layer]
                    for layer in last_event["attention_probabilities"]
                ],
                "attention_gradients": [
                    [[node.grad for node in head] for head in layer]
                    for layer in last_event["attention_probabilities"]
                ],
                "probabilities": [node.data for node in last_event["prediction"]],
            },
        }

    def _as_matrix(self, name, flat):
        matrix = self.state_dict[name]
        result = []
        cursor = 0
        for row in matrix:
            result.append(flat[cursor : cursor + len(row)])
            cursor += len(row)
        return result

    @staticmethod
    def _sample_indices(length, count=8):
        if length <= count:
            return list(range(length))
        return sorted({round(index * (length - 1) / (count - 1)) for index in range(count)})

    def _forward_matrix_sample(self, name, rows=None, columns=None):
        matrix = self.state_dict[name]
        rows = self._sample_indices(len(matrix)) if rows is None else list(rows)
        columns = self._sample_indices(len(matrix[0])) if columns is None else list(columns)
        previous = self.previous_weights[name]
        row_offsets = []
        offset = 0
        for matrix_row in matrix:
            row_offsets.append(offset)
            offset += len(matrix_row)
        return {
            "rows": rows,
            "columns": columns,
            "values": [[previous[row_offsets[row] + column] for column in columns] for row in rows],
        }

    def _current_matrix_sample(self, name, rows, columns):
        matrix = self.state_dict[name]
        return {
            "rows": list(rows),
            "columns": list(columns),
            "values": [[matrix[row][column].data for column in columns] for row in rows],
        }

    def _gradient_matrix_sample(self, name, rows, columns):
        matrix = self.state_dict[name]
        gradients = self.pending_backward["group_gradients"][name]
        row_offsets = []
        offset = 0
        for matrix_row in matrix:
            row_offsets.append(offset)
            offset += len(matrix_row)
        return {
            "rows": list(rows),
            "columns": list(columns),
            "values": [[gradients[row_offsets[row] + column] for column in columns] for row in rows],
        }

    def _surfaces(self, name, deltas):
        weight_matrix = [[parameter.data for parameter in row] for row in self.state_dict[name]]
        delta_matrix = self._as_matrix(name, deltas)
        weights = block_mean(weight_matrix, self.surface_size)
        delta = block_mean(delta_matrix, self.surface_size)
        previous_ema = self.ema_surface_deltas.get(
            name, [[0.0] * len(delta[0]) for _ in delta]
        )
        ema = [
            [self.smoothing * value + (1 - self.smoothing) * previous_ema[row][column]
             for column, value in enumerate(delta_row)]
            for row, delta_row in enumerate(delta)
        ]
        self.ema_surface_deltas[name] = ema
        return {"weight": weights, "delta": delta, "ema_delta": [row[:] for row in ema]}

    def finish_update(self, step, adam_m, adam_v):
        if self.pending_backward is None:
            return None
        group_stats = {}
        surfaces = {}
        weight_samples = {}
        update_vectors = {}
        next_previous_weights = {}
        next_previous_deltas = {}
        for name, group in self.groups.items():
            current = [parameter.data for parameter in group]
            previous = self.previous_weights[name]
            deltas = [value - old for value, old in zip(current, previous)]
            previous_delta = self.previous_deltas[name]
            acceleration = [delta - old_delta for delta, old_delta in zip(deltas, previous_delta)]
            gradient_values = self.pending_backward["group_gradients"][name]
            start, end = self.group_slices[name]
            moments_m = adam_m[start:end]
            moments_v = adam_v[start:end]
            stats = {
                "weight": vector_stats(current),
                "delta": vector_stats(deltas),
                "acceleration": vector_stats(acceleration),
                "gradient": self.pending_backward["group_gradient_stats"][name],
                "adam_m": vector_stats(moments_m),
                "adam_v": vector_stats(moments_v),
                "sign_flips": sum(old * new < 0 for old, new in zip(previous, current)),
                "cumulative_path": self.cumulative_path[name] + sum(abs(value) for value in deltas) / len(deltas),
                "parameter_count": len(group),
            }
            group_stats[name] = stats
            self.cumulative_path[name] = stats["cumulative_path"]
            update_vectors[name] = deltas
            next_previous_weights[name] = current
            next_previous_deltas[name] = deltas
            surfaces[name] = self._surfaces(name, deltas)
            matrix = self.state_dict[name]
            for row, column in {(0, 0), (len(matrix) // 2, len(matrix[0]) // 2), (len(matrix) - 1, len(matrix[0]) - 1)}:
                sample_key = f"{name}[{row},{column}]"
                weight_samples[sample_key] = {
                    "value": matrix[row][column].data,
                    "delta": matrix[row][column].data - self._previous_matrix_value(name, row, column),
                }

        last = self.pending_backward["last"]
        for name, row in (("wte", last["token_id"]), ("wpe", last["position"]), ("lm_head", last["predicted_id"])):
            parameter = self.state_dict[name][row][0]
            weight_samples[f"{name}[{row},0]"] = {
                "value": parameter.data,
                "delta": parameter.data - self._previous_matrix_value(name, row, 0),
            }

        layer_offset = 1 + 5 * self.layer
        stages = last["stage_values"]
        if not stages:
            raise ValueError("the last token must contain at least one activation stage")
        def stage_at(index):
            return stages[min(index, len(stages) - 1)]

        attention_inputs = stage_at(layer_offset)
        mlp_inputs = stage_at(layer_offset + 2)
        mlp_hidden = stage_at(layer_offset + 3)
        mlp_outputs = stage_at(layer_offset + 4)
        probabilities = last["probabilities"]
        top_tokens = sorted(range(len(probabilities)), key=probabilities.__getitem__, reverse=True)[:8]
        indices = {
            "attention_inputs": self._sample_indices(len(attention_inputs)),
            "queries": self._sample_indices(len(last["qkv_values"][self.layer]["q"])),
            "mlp_inputs": self._sample_indices(len(mlp_inputs)),
            "mlp_hidden": self._sample_indices(len(mlp_hidden)),
            "mlp_outputs": self._sample_indices(len(mlp_outputs)),
            "vocabulary": top_tokens,
        }
        pre_update_inputs = {}
        for name, row in (("wte", last["token_id"]), ("wpe", last["position"])):
            pre_update_inputs[name] = self._forward_matrix_sample(
                name,
                rows=[row],
                columns=list(range(len(self.state_dict[name][row]))),
            )["values"][0]
        forward_weights = {
            "wte": self._forward_matrix_sample(
                "wte",
                rows=[last["token_id"]],
                columns=indices["attention_inputs"],
            ),
            "wpe": self._forward_matrix_sample(
                "wpe",
                rows=[last["position"]],
                columns=indices["attention_inputs"],
            ),
            "layer%d.attn_wq" % self.layer: self._forward_matrix_sample(
                "layer%d.attn_wq" % self.layer,
                indices["queries"],
                indices["attention_inputs"],
            ),
            "layer%d.mlp_fc1" % self.layer: self._forward_matrix_sample(
                "layer%d.mlp_fc1" % self.layer,
                indices["mlp_hidden"],
                indices["mlp_inputs"],
            ),
            "layer%d.mlp_fc2" % self.layer: self._forward_matrix_sample(
                "layer%d.mlp_fc2" % self.layer,
                indices["mlp_outputs"],
                indices["mlp_hidden"],
            ),
            "lm_head": self._forward_matrix_sample(
                "lm_head",
                indices["vocabulary"],
                indices["mlp_outputs"],
            ),
        }
        post_update_weights = {
            name: self._current_matrix_sample(name, sample["rows"], sample["columns"])
            for name, sample in forward_weights.items()
        }
        sampled_gradients = {
            name: self._gradient_matrix_sample(name, sample["rows"], sample["columns"])
            for name, sample in forward_weights.items()
        }

        layer_cosines = {}
        for layer_index in range(len(last["qkv_values"])):
            prefix = f"layer{layer_index}.attn_"
            for left, right in (("wq", "wk"), ("wq", "wv"), ("wk", "wv")):
                left_name, right_name = prefix + left, prefix + right
                if left_name in update_vectors and right_name in update_vectors:
                    layer_cosines[f"L{layer_index} {left[-1].upper()}:{right[-1].upper()}"] = cosine_similarity(
                        update_vectors[left_name], update_vectors[right_name]
                    )

        snapshot = {
            "step": step,
            "loss": self.pending_backward["loss"],
            "learning_rate": self.pending_backward["learning_rate"],
            "tokens": self.pending_backward["tokens"],
            "last": last,
            "feature_indices": indices,
            "forward_inputs": pre_update_inputs,
            "forward_weights": forward_weights,
            "post_update_weights": post_update_weights,
            "sampled_gradients": sampled_gradients,
            "group_stats": group_stats,
            "surfaces": surfaces,
            "weight_samples": weight_samples,
            "layer_update_cosines": layer_cosines,
            "update_count": self.update_count + 1,
        }
        # Every weight, kept beside the snapshot so the retained history stays small.
        self.latest_tensors = {
            key: {name: self._as_matrix(name, values[name]) for name in self.groups}
            for key, values in (
                ("before", self.previous_weights),
                ("after", next_previous_weights),
                ("gradient", self.pending_backward["group_gradients"]),
            )
        }
        self.previous_weights.update(next_previous_weights)
        self.previous_deltas.update(next_previous_deltas)
        self.update_count += 1
        self.latest = snapshot
        self.history.append(snapshot)
        self.forward_events = []
        self.pending_backward = None
        return snapshot

    def _previous_matrix_value(self, name, row, column):
        matrix = self.state_dict[name]
        flat_index = sum(len(previous_row) for previous_row in matrix[:row]) + column
        return self.previous_weights[name][flat_index]


class TerminalKeyboard:
    def poll(self):
        if not sys.stdin.isatty() or termios is None or tty is None:
            return None
        descriptor = sys.stdin.fileno()
        previous_mode = termios.tcgetattr(descriptor)
        try:
            tty.setcbreak(descriptor)
            readable, _, _ = select.select([sys.stdin], [], [], 0)
            return sys.stdin.read(1) if readable else None
        finally:
            termios.tcsetattr(descriptor, termios.TCSADRAIN, previous_mode)


class ScaleBank:
    """Keep raw scales separate from the optional EMA display scale."""

    def __init__(self, initial_scales, mode="adaptive", alpha=0.12):
        self.initial_scales = dict(initial_scales)
        self.fixed = {f"W:{name}": value for name, value in initial_scales.items()}
        self.adaptive = dict(self.fixed)
        self.mode = mode
        self.alpha = alpha

    def observe(self, key, raw_scale, floor=1e-9):
        raw_scale = max(raw_scale, floor)
        if key not in self.fixed:
            self.fixed[key] = raw_scale
            self.adaptive[key] = raw_scale
        else:
            self.adaptive[key] = self.alpha * raw_scale + (1 - self.alpha) * self.adaptive[key]

    def get(self, key, fallback=1.0):
        values = self.fixed if self.mode == "fixed" else self.adaptive
        return max(values.get(key, fallback), 1e-9)


class AsciiRenderer:
    MODES = (
        "hybrid", "organism", "landscape", "geometry", "storm", "spectrogram",
        "memory", "topology", "weights", "gradients", "activations", "attention",
        "surface", "trace", "rain",
    )
    ASCII_POS = ".:-=+*#%@"
    ASCII_NEG = ",;!~^oxX$"
    UNICODE_POS = ".░▒▓█"
    UNICODE_NEG = ".▁▂▃▄"

    def __init__(
        self,
        collector,
        token_chars,
        total_steps,
        mode="hybrid",
        refresh_every=1,
        speed=1.0,
        threshold=0.25,
        blink_strength=0.5,
        smoothing=0.3,
        scale_mode="adaptive",
        charset="ascii",
        blink=True,
        color=True,
        reduced_motion=False,
    ):
        self.collector = collector
        self.token_chars = token_chars
        self.total_steps = total_steps
        self.mode = mode
        self.refresh_every = refresh_every
        self.speed = speed
        self.threshold = threshold
        self.blink_strength = blink_strength
        self.smoothing = smoothing
        self.scale_mode = scale_mode
        self.charset = charset
        self.blink = blink
        self.color = color and sys.stdout.isatty()
        self.reduced_motion = reduced_motion
        self.keyboard = TerminalKeyboard()
        self.enabled = True
        self.paused = False
        self.details = True
        self.surface_size = min(8, collector.surface_size)
        self.started = time.perf_counter()
        self.last_rendered_step = 0
        self.tty = sys.stdout.isatty() and sys.stdin.isatty()
        self.layer = collector.layer
        self.scales = ScaleBank(collector.initial_scales, mode=scale_mode)
        self._scale_step = 0

    def _paint(self, text, code):
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def _observe_scales(self, snapshot):
        if snapshot["step"] == self._scale_step:
            return
        for name, stats in snapshot["group_stats"].items():
            self.scales.observe(f"W:{name}", stats["weight"]["abs_p90"], self.collector.initial_scales[name])
            self.scales.observe(f"D:{name}", stats["delta"]["abs_p90"], 1e-9)
            self.scales.observe(f"G:{name}", stats["gradient"]["abs_p90"], 1e-9)
        last = snapshot["last"]
        for stage_index, values in enumerate(last["stage_values"]):
            self.scales.observe(f"A:{stage_index}", vector_stats(values)["abs_p90"], 1e-9)
            self.scales.observe(f"AG:{stage_index}", vector_stats(last["stage_gradients"][stage_index])["abs_p90"], 1e-9)
        for layer_index, stage in enumerate(last["qkv_values"]):
            for name, values in stage.items():
                self.scales.observe(f"QKV:{layer_index}:{name}", vector_stats(values)["abs_p90"], 1e-9)
        self.scales.observe("LOSS", abs(snapshot["loss"] - 3.0), 1e-6)
        for layer_index, layer in enumerate(last["attention_probabilities"]):
            for head_index, values in enumerate(layer):
                self.scales.observe(f"ATTN:{layer_index}:{head_index}", vector_stats(values)["abs_p90"], 1e-9)
                self.scales.observe(f"ATTNLOG:{layer_index}:{head_index}", vector_stats(last["attention_logits"][layer_index][head_index])["abs_p90"], 1e-9)
                self.scales.observe(f"ATTNG:{layer_index}:{head_index}", vector_stats(last["attention_gradients"][layer_index][head_index])["abs_p90"], 1e-9)
        self._scale_step = snapshot["step"]

    def _glyph(self, value, key, fallback=1.0):
        scale = self.scales.get(key, fallback)
        if abs(value) <= scale * 0.015:
            return "."
        positive = self.UNICODE_POS if self.charset == "unicode" else self.ASCII_POS
        negative = self.UNICODE_NEG if self.charset == "unicode" else self.ASCII_NEG
        index = min(len(positive) - 1, int(abs(value) / scale * (len(positive) - 1)))
        return (positive if value >= 0 else negative)[index]

    def _char(self, token_id):
        return self.token_chars[token_id] if token_id < len(self.token_chars) else "BOS"

    def _sample(self, snapshot, name, row=0, column=0):
        return snapshot["weight_samples"].get(f"{name}[{row},{column}]", {"value": 0.0, "delta": 0.0})

    def _stage_grid(self, values, stage_index, size=4):
        if not values:
            return [" " * size] * size
        grid = block_mean([values[index:index + size] for index in range(0, len(values), size)], size)
        rows = ["".join(self._glyph(value, f"A:{stage_index}") for value in row[:size]).ljust(size) for row in grid[:size]]
        return (rows + [" " * size] * size)[:size]

    def _organism(self, snapshot):
        last = snapshot["last"]
        selected_tokens = snapshot["tokens"][-16:]
        sequence = "".join(self._char(item["token_id"]) for item in selected_tokens)
        lines = [
            "NEURAL ORGANISM | fixed topology; node texture is activation, connectors are observed weights",
            f"  input sequence: {sequence!r}  ({len(snapshot['tokens'])} actual token forwards; last token target={self._char(last['target_id'])})",
            "  feature grids are 4x4 index projections; channels have no native 2D adjacency",
        ]
        stages = last["stage_values"]
        embed = self._stage_grid(stages[0], 0)
        hidden_index = min(1 + 5 * self.layer + 4, len(stages) - 1)
        hidden = self._stage_grid(stages[hidden_index], hidden_index)
        lines.append("    EMBEDDING TISSUE       ATTENTION FIELD       MLP OUTPUT TISSUE")
        for row in range(4):
            attention_rows = []
            if self.layer < len(last["attention_probabilities"]):
                for head_index, head in enumerate(last["attention_probabilities"][self.layer]):
                    attention_rows.append("".join(self._glyph(value, f"ATTN:{self.layer}:{head_index}") for value in head))
            attention = attention_rows[row % len(attention_rows)] if attention_rows else ""
            lines.append(f"    |{embed[row]}|  ==>  H{row % max(len(attention_rows), 1)} [{attention:<16}]  ==>  |{hidden[row]}|")
        attention_focus = [
            max(head, default=0.0)
            for head in (last["attention_probabilities"][self.layer] if self.layer < len(last["attention_probabilities"]) else [])
        ]
        lines.append(f"  head focus peaks: {['%.3f' % value for value in attention_focus]}  |  loss is document-mean, not a node value")
        return lines

    def _topology(self, snapshot):
        last = snapshot["last"]
        predicted_id = last["predicted_id"]
        confidence = last["confidence"]
        qkv = last["qkv_values"]
        q_values = qkv[self.layer]["q"] if self.layer < len(qkv) else []
        q_key = f"QKV:{self.layer}:q"
        q_mark = "".join(self._glyph(value, q_key) for value in q_values[:8])
        embed_mark = "".join(self._glyph(value, "A:0") for value in last["stage_values"][0][:8])
        output_stage = min(1 + 5 * self.layer + 4, len(last["stage_values"]) - 1)
        output_mark = "".join(self._glyph(value, f"A:{output_stage}") for value in last["stage_values"][output_stage][:8])
        attention = last["attention_probabilities"][self.layer] if self.layer < len(last["attention_probabilities"]) else []
        focus = max((max(head, default=0.0) for head in attention), default=0.0)
        predicted_char = self._char(predicted_id)
        connectors = [
            (f"wte[{last['token_id']},0]", self._sample(snapshot, "wte", last["token_id"], 0), "wte"),
            (f"attn_wq[0,0]", self._sample(snapshot, f"layer{self.layer}.attn_wq"), f"layer{self.layer}.attn_wq"),
            (f"attn_wo[0,0]", self._sample(snapshot, f"layer{self.layer}.attn_wo"), f"layer{self.layer}.attn_wo"),
            (f"mlp_fc1[0,0]", self._sample(snapshot, f"layer{self.layer}.mlp_fc1"), f"layer{self.layer}.mlp_fc1"),
            (f"lm_head[{predicted_id},0]", self._sample(snapshot, "lm_head", predicted_id, 0), "lm_head"),
        ]
        max_delta = max((stats["delta"]["rms"] for stats in snapshot["group_stats"].values()), default=0.0)
        edge_patterns = []
        for label, sample, group_name in connectors:
            weight = sample["value"]
            delta = sample["delta"]
            scale = self.scales.get(f"W:{group_name}", 1.0)
            density = max(1, min(5, 1 + round(abs(weight) / scale * 4)))
            glyph = ("=" if weight >= 0 else "~") * density
            color = "32" if weight >= 0 else "31"
            strength = abs(delta) / max_delta * self.blink_strength if max_delta else 0.0
            mark = "!" * (1 + round(strength * 2)) if self.blink and strength >= self.threshold else ""
            edge_patterns.append(f"{label}:{self._paint(glyph, color)}{mark} dW={delta:+.1e}")
        lines = [
            "TOPOLOGY (fixed architecture): TOKEN -> EMBED/RMS -> QKV/ATTENTION -> MLP -> VOCAB",
            f"  [{self._char(last['token_id'])}] {embed_mark} ==> [Q:{q_mark}] --Pmax={focus:.3f}--> [H:{output_mark}] ==> [OUT:{predicted_char} p={confidence:.3f}] target={self._char(last['target_id'])}",
            "  observed weight edges (pattern sign/density from W; ! strength from sampled delta threshold):",
        ]
        lines.extend(f"    {edge}" for edge in edge_patterns)
        return lines

    def _weights(self, snapshot):
        lines = ["WEIGHT / UPDATE / ADAM | exact per-matrix summaries; quantiles are over every scalar in that matrix"]
        lines.append(" tensor                  mean W     std W      p10/p50/p90 W        rms dW    rms d2W   flips   path/weight    rms G     rms m/v")
        for name, stats in snapshot["group_stats"].items():
            weight, delta, accel = stats["weight"], stats["delta"], stats["acceleration"]
            grad, moment1, moment2 = stats["gradient"], stats["adam_m"], stats["adam_v"]
            short = name.replace(f"layer{self.layer}.", "L*." )
            row = (
                f" {short:20} {weight['mean']:+.2e} {weight['std']:.2e} "
                f"{weight['p10']:+.2e}/{weight['p50']:+.2e}/{weight['p90']:+.2e} "
                f"{delta['rms']:.2e} {accel['rms']:.2e} {stats['sign_flips']:5d} "
                f"{stats['cumulative_path']:.2e} {grad['rms']:.2e} {moment1['rms']:.2e}/{moment2['rms']:.2e}"
            )
            lines.append(self._paint(row, "32" if weight["mean"] >= 0 else "31"))
        lines.append("d2W = RMS(current delta - prior delta); path/weight = cumulative mean absolute movement; m/v are Adam buffers.")
        return lines

    def _activations(self, snapshot):
        attention_stage = min(1 + 5 * self.layer, len(snapshot["last"]["stage_values"]) - 1)
        hidden_stage = min(1 + 5 * self.layer + 3, len(snapshot["last"]["stage_values"]) - 1)
        output_stage = min(1 + 5 * self.layer + 4, len(snapshot["last"]["stage_values"]) - 1)
        lines = ["ACTIVATION TISSUE | each row is an actual token; A=input-to-attention, R=post-ReLU MLP, O=layer output"]
        for token in snapshot["tokens"]:
            attention_values = token["stage_values"][attention_stage]
            hidden_values = token["stage_values"][hidden_stage]
            output_values = token["stage_values"][output_stage]
            attention_texture = "".join(self._glyph(value, f"A:{attention_stage}") for value in attention_values)
            hidden_texture = "".join(self._glyph(value, f"A:{hidden_stage}") for value in hidden_values)
            output_texture = "".join(self._glyph(value, f"A:{output_stage}") for value in output_values)
            gradients = token["stage_gradients"][output_stage]
            grad_scale = max(vector_stats(gradients)["abs_p90"], 1e-9)
            grad_texture = "".join("^" if value > 0 else "v" if value < 0 else "." for value in gradients)
            sparsity = sum(value <= 0 for value in hidden_values) / max(len(hidden_values), 1)
            lines.append(f"  {token['position']:02d} {self._char(token['token_id'])!r} A[{attention_texture}] R[{hidden_texture}] O[{output_texture}] ReLU-zero={sparsity:.0%} G[{grad_texture}] G-rms={vector_stats(gradients)['rms']:.1e} scaleG={grad_scale:.1e}")
        return lines

    def _attention(self, snapshot):
        last = snapshot["last"]
        probabilities = last["attention_probabilities"]
        logits = last["attention_logits"]
        gradients = last["attention_gradients"]
        if self.layer >= len(probabilities):
            return ["ATTENTION: selected layer unavailable"]
        lines = ["ATTENTION | raw scaled QK logits, softmax probabilities, entropy and effective context count"]
        for head_index, values in enumerate(probabilities[self.layer]):
            raw = logits[self.layer][head_index]
            grad = gradients[self.layer][head_index]
            entropy = -sum(value * math.log(max(value, 1e-12)) for value in values)
            effective = math.exp(entropy)
            score_line = "".join(self._glyph(value, f"ATTN:{self.layer}:{head_index}") for value in values)
            raw_line = "".join(self._glyph(value, f"ATTNLOG:{self.layer}:{head_index}") for value in raw)
            grad_scale = max(vector_stats(grad)["abs_p90"], 1e-9)
            grad_line = "".join(self._glyph(value, f"ATTNG:{self.layer}:{head_index}", grad_scale) for value in grad)
            lines.append(f"  H{head_index} P[{score_line}] H={entropy:.3f} eff={effective:.2f}/{len(values)} max={max(values, default=0.0):.3f}")
            lines.append(f"     QK[{raw_line}] dP[{grad_line}]")
        return lines

    def _surface_lines(self, snapshot, name, size=None):
        size = size or self.surface_size
        surface = snapshot["surfaces"][name]
        matrix = surface["weight"]
        delta = surface["delta"]
        ema = surface["ema_delta"]
        matrix = block_mean(matrix, size)
        delta = block_mean(delta, size)
        ema = block_mean(ema, size)
        lines = [f"  {name}: W scale={self.scales.get(f'W:{name}'):.2e} dW scale={self.scales.get(f'D:{name}'):.2e} ({self.scale_mode})"]
        lines.append(f"    W  {''.join(str(index % 10) for index in range(len(matrix[0])))}    dW / EMA are distinct visual channels")
        for row, delta_row, ema_row in zip(matrix, delta, ema):
            w_text = "".join(self._glyph(value, f"W:{name}") for value in row)
            d_text = "".join(self._glyph(value, f"D:{name}") for value in delta_row)
            ema_text = "".join(self._glyph(value, f"D:{name}") for value in ema_row)
            lines.append(f"    {w_text}   {d_text}   {ema_text}")
        return lines

    def _landscape(self, snapshot):
        name = f"layer{self.layer}.attn_wq"
        lines = ["WEIGHT LANDSCAPE | block-mean tensor projection; W = observed, dW = exact update, EMA = visual-only smoother"]
        lines.extend(self._surface_lines(snapshot, name))
        lines.append(f"  EMA alpha={self.collector.smoothing:.2f}; it changes texture only, never model values or update count.")
        return lines

    def _geometry(self, snapshot):
        lines = ["TENSOR GEOMETRY | each 4x4 facet is a block-mean projection of the full tensor; not individual weights"]
        for name in snapshot["surfaces"]:
            lines.extend(self._surface_lines(snapshot, name, size=4))
        return lines

    def _gradients(self, snapshot):
        last = snapshot["last"]
        output_stage = min(1 + 5 * self.layer + 4, len(last["stage_gradients"]) - 1)
        values = last["stage_gradients"][output_stage]
        scale = max(vector_stats(values)["abs_p90"], 1e-9)
        signs = "".join("^" if value > 0 else "v" if value < 0 else "." for value in values)
        density = "".join(self._glyph(value, f"AG:{output_stage}", scale) for value in values)
        lines = ["GRADIENT STORM | arrows show actual sign; density shows magnitude, reverse direction is conceptual chain-rule flow"]
        lines.append(f"  LOGITS <- MLP <- ATTENTION <- EMBED  {signs}")
        lines.append(f"  dLoss/dh [{density}] rms={vector_stats(values)['rms']:.2e} scale={scale:.2e}")
        qkv = last["qkv_gradients"]
        if self.layer < len(qkv):
            for name, gradient in qkv[self.layer].items():
                wave = "".join("^" if value > 0 else "v" if value < 0 else "." for value in gradient)
                lines.append(f"  d{name.upper()} {wave} rms={vector_stats(gradient)['rms']:.2e}")
        for name, stats in snapshot["group_stats"].items():
            lines.append(f"  dLoss/d{name:20} rms={stats['gradient']['rms']:.2e} mean={stats['gradient']['mean']:+.2e}")
        return lines

    def _spectrogram(self, snapshot):
        history = list(self.collector.history)[-24:]
        names = list(snapshot["group_stats"])
        abbreviations = [name.replace(f"layer{self.layer}.", "L.").replace("attn_", "a") for name in names]
        lines = ["NEURAL SPECTROGRAM | rows are actual optimizer updates; columns are tensors; sign is mean dW"]
        lines.append("  step " + "".join(f"{index % 10}" for index in range(len(names))) + "   loss")
        for item in history:
            cells = []
            for name in names:
                stats = item["group_stats"][name]
                scale = self.scales.get(f"D:{name}", 1e-9)
                mean_delta = stats["delta"]["mean"]
                magnitude = stats["delta"]["rms"]
                mapped_value = math.copysign(magnitude, mean_delta) if mean_delta else magnitude
                cell = self._glyph(mapped_value, f"D:{name}") if magnitude > scale * 0.015 else "."
                if stats["sign_flips"]:
                    cell = "!" if self.blink else cell
                cells.append(cell)
            loss_glyph = self._glyph(item["loss"] - 3.0, "LOSS", 1.0)
            lines.append(f"  {item['step']:4d}  {''.join(cells)}   {loss_glyph} {item['loss']:.3f}")
        lines.append("  columns: " + " ".join(f"{index}:{name}" for index, name in enumerate(abbreviations)))
        lines.append("  Glyph brightness uses per-tensor delta RMS; glyph family follows mean-delta sign; numeric summaries remain raw.")
        lines.append("  Scale: fixed W=p90 at init, fixed dW/G=first observed p90; adaptive=EMA of observed p90.")
        return lines

    def _memory(self, snapshot):
        history = list(self.collector.history)
        old = history[0]
        lines = ["TEMPORAL MEMORY | oldest retained and current observed snapshots; cumulative path is mean |dW| per scalar/update"]
        lines.append(f"  retained steps {old['step']} -> {snapshot['step']} of {self.total_steps}; no synthetic frames stored")
        for name, stats in snapshot["group_stats"].items():
            old_stats = old["group_stats"][name]
            lines.append(
                f"  {name:20} dRMS {old_stats['delta']['rms']:.2e}->{stats['delta']['rms']:.2e} "
                f"accel={stats['acceleration']['rms']:.2e} flips={stats['sign_flips']} path={stats['cumulative_path']:.2e}"
            )
        lines.append("  Q/K/V update cosine (same-layer update direction; correlation is descriptive, not causal):")
        lines.extend(f"    {name} {value:+.3f}" for name, value in snapshot["layer_update_cosines"].items())
        return lines

    def _trace(self, snapshot):
        history = list(self.collector.history)[-48:]
        width, height = 48, 7
        if not history:
            return ["TEMPORAL TRACE: waiting for update"]
        global_delta = []
        for item in history:
            total = sum(stats["parameter_count"] for stats in item["group_stats"].values())
            square_sum = sum(stats["parameter_count"] * stats["delta"]["rms"] ** 2 for stats in item["group_stats"].values())
            global_delta.append(math.sqrt(square_sum / total))
        lines = ["TEMPORAL TRACE | actual per-update Loss and all-parameter RMS delta"]
        for values, marker in (([item["loss"] for item in history], "L"), (global_delta, "d")):
            low, high = min(values), max(values)
            if low == high:
                high = low + max(abs(low) * 0.05, 1e-9)
            grid = [[" "] * width for _ in range(height)]
            for index, value in enumerate(values):
                column = round(index * (width - 1) / max(len(values) - 1, 1))
                row = round((high - value) / (high - low) * (height - 1))
                grid[max(0, min(height - 1, row))][column] = marker
            lines.extend("  " + "".join(row) for row in grid)
            lines.append(f"  range {low:.3e} .. {high:.3e}")
        return lines

    def _rain(self, snapshot):
        name = f"layer{self.layer}.attn_wq"
        key = f"{name}[0,0]"
        lines = [f"MATRIX RAIN | observed history of {key}; each row is an optimizer update, not generated noise"]
        for item in list(self.collector.history)[-16:]:
            sample = item["weight_samples"].get(key)
            if sample:
                glyph = self._glyph(sample["value"], f"W:{name}")
                lines.append(f"  {item['step']:5d} {glyph} W={sample['value']:+.5f} dW={sample['delta']:+.2e}")
        return lines

    def render(self, snapshot, replay=False):
        last = snapshot["last"]
        elapsed = max(time.perf_counter() - self.started, 1e-9)
        rate = snapshot["step"] / elapsed
        status = "HISTORY REPLAY" if replay else "PAUSED" if self.paused else "LIVE"
        scale_label = f"{self.scale_mode} glyph scales" + (f" (EMA alpha={self.scales.alpha:.2f})" if self.scale_mode == "adaptive" else " (W:init p90, dW/G:first-observed p90)")
        lines = [
            f"MICROGPT EVOLVED | {status} | update {snapshot['step']}/{self.total_steps} | {self.mode} | L{self.layer}",
            f"loss={snapshot['loss']:.5f} lr={snapshot['learning_rate']:.4g} updates/s={rate:.1f} params={len(self.collector.params)} frames={len(self.collector.history)}",
            f"scale={scale_label} smoothing={self.collector.smoothing:.2f} threshold={self.threshold:.2f} emphasis={self.blink_strength:.2f}",
            "time: token activations/attention and gradients are pre-Adam; W/dW/m/v are post-Adam; EMA is view-only; no interpolated model state",
        ]
        panels = {
            "organism": self._organism,
            "topology": self._topology,
            "weights": self._weights,
            "gradients": self._gradients,
            "activations": self._activations,
            "attention": self._attention,
            "landscape": self._landscape,
            "surface": self._landscape,
            "geometry": self._geometry,
            "storm": self._gradients,
            "spectrogram": self._spectrogram,
            "memory": self._memory,
            "trace": self._trace,
            "rain": self._rain,
        }
        selected = ["_organism", "topology", "attention", "weights", "spectrogram"] if self.mode == "hybrid" else [self.mode]
        for name in selected:
            lines.append("")
            if name == "_organism":
                lines.extend(self._organism(snapshot))
            else:
                lines.extend(panels[name](snapshot))
        lines.extend([
            "",
            "Keys: p pause | m mode | +/- speed | [/] threshold | b emphasis | f scale | u smoothing | l layer | z/x zoom | r replay | q hide (training continues)",
        ])
        if not self.details:
            lines = lines[:4] + lines[-2:]
        return "\n".join(lines)

    def _write(self, text):
        sys.stdout.write("\033[H\033[J" + text)
        sys.stdout.flush()

    def _handle_key(self, key):
        if key in ("p", " "):
            self.paused = not self.paused
        elif key == "m":
            self.mode = self.MODES[(self.MODES.index(self.mode) + 1) % len(self.MODES)]
        elif key in ("+", "="):
            self.speed = min(8.0, self.speed * 1.25)
        elif key == "-":
            self.speed = max(0.1, self.speed / 1.25)
        elif key == "[":
            self.threshold = max(0.0, self.threshold - 0.05)
        elif key == "]":
            self.threshold = min(1.0, self.threshold + 0.05)
        elif key == "b":
            self.blink = not self.blink
        elif key == ",":
            self.blink_strength = max(0.0, self.blink_strength - 0.1)
        elif key == ".":
            self.blink_strength = min(1.0, self.blink_strength + 0.1)
        elif key == "f":
            self.scale_mode = "fixed" if self.scale_mode == "adaptive" else "adaptive"
            self.scales.mode = self.scale_mode
        elif key == "u":
            self.collector.smoothing = 0.1 if self.collector.smoothing >= 0.5 else self.collector.smoothing + 0.2
        elif key == "l":
            self.layer = (self.layer + 1) % max(len(snapshot_layers(self.collector.latest)), 1)
            self.collector.layer = self.layer
        elif key == "z":
            self.surface_size = min(self.collector.surface_size, self.surface_size + 2)
        elif key == "x":
            self.surface_size = max(2, self.surface_size - 2)
        elif key == "d":
            self.details = not self.details
        elif key == "r":
            self._replay()
        elif key == "q":
            self.enabled = False

    def _replay(self):
        if self.reduced_motion:
            return
        for snapshot in list(self.collector.history)[-16:]:
            self._write(self.render(snapshot, replay=True))
            time.sleep(0.04 / self.speed)

    def update(self, snapshot):
        if snapshot is None:
            return
        self._observe_scales(snapshot)
        if not self.enabled or not self.tty:
            return
        if snapshot["step"] % self.refresh_every == 0:
            self._write(self.render(snapshot))
            self.last_rendered_step = snapshot["step"]
            if not self.reduced_motion:
                time.sleep(0.01 / self.speed)
        key = self.keyboard.poll()
        if key:
            self._handle_key(key)
        while self.paused and self.enabled:
            self._write(self.render(snapshot))
            time.sleep(0.08)
            key = self.keyboard.poll()
            if key:
                self._handle_key(key)

    def finish(self):
        if self.collector.latest is None or not self.enabled:
            return
        if not self.tty:
            print(self.render(self.collector.latest))
        elif self.last_rendered_step != self.collector.latest["step"]:
            self._write(self.render(self.collector.latest))


def snapshot_layers(snapshot):
    if not snapshot:
        return 1
    return max(len(snapshot["last"]["qkv_values"]), 1)


class NeuralObservatoryRendererMixin:
    EVENT_MARKS = {
        "weight_delta_spike": "DW",
        "weight_delta_contraction": "dW",
        "gradient_spike": "GR",
        "gradient_drop": "g-",
        "weight_sign_flip_burst": "WF",
        "weight_sign_flip_reduction": "wf",
        "activation_shift": "AC",
        "activation_sparsity_shift": "SP",
        "attention_distribution_shift": "AT",
        "loss_shift": "LS",
        "update_direction_alignment": "CO",
        "non_finite_observation": "!!",
    }

    def __init__(self, *args, event_engine, inspect=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.event_engine = event_engine
        self.inspect_open = inspect
        self.selected_event_id = None
        self.selected_tensor_index = 0
        self.updates_observed = 0
        self.events_this_update = []
        self.event_analysis_ms = 0.0
        self.render_time_ms = 0.0
        self.render_count = 0
        self.event_overlay = True
        self.last_frame = ""
        self.last_live_snapshot = None

    def _selected_event(self):
        if self.selected_event_id:
            found = self.event_engine.get(self.selected_event_id)
            if found:
                return found
        recent = self.event_engine.recent(1)
        return recent[-1] if recent else None

    def _event_anchor(self, event):
        if not event:
            return (0.0, 0.0, 0.0)
        tensor = event.get("tensor", "")
        surface_names = [
            f"layer{self.current_layer}.attn_wq",
            f"layer{self.current_layer}.mlp_fc1",
            f"layer{self.current_layer}.mlp_fc2",
            "lm_head",
        ]
        if tensor in surface_names:
            index = surface_names.index(tensor)
            return (-1.8 + index * 1.2, 0.0, 1.2)
        if "attention" in tensor or "entropy" in event.get("metric", ""):
            return (-0.12, -0.15, 1.3)
        if "activation" in tensor:
            return (0.65, 0.1, 1.2)
        return (0.0, 1.45, 1.2)

    def _draw_scene(self, raster, snapshot):
        super()._draw_scene(raster, snapshot)
        if self.view != "space" or not self.event_overlay:
            return
        event = self._selected_event()
        if not event:
            return
        anchor = self._event_anchor(event)
        raster.point(anchor, "!" if self.charset == "ascii" else "◆", radius=1)
        age = snapshot["step"] - event["step"]
        suffix = " NOW" if age == 0 else f" AGE+{age} (current state)"
        raster.screen_text(1, 2, f"OBSERVED EVENT {event['event_id']} {event['kind']} step={event['step']}{suffix}")

    def _source_snapshot(self, event):
        if not event:
            return None
        return next((item for item in self.collector.history if item["step"] == event["step"]), None)

    def _tensor_summary(self, snapshot, tensor, event=None):
        if not snapshot:
            return ["  source snapshot is not in the in-memory history window"]
        stats = snapshot["group_stats"].get(tensor)
        if not stats:
            if tensor == "loss":
                lines = [
                    f"  observed document mean loss={snapshot['loss']:.8f} learning-rate={snapshot['learning_rate']:.8g} token-forwards={len(snapshot['tokens'])}",
                    "  loss event is a temporal deviation candidate; it does not identify a causal decision or parameter",
                ]
                if snapshot["tokens"]:
                    worst = min(snapshot["tokens"], key=lambda token: token["target_probability"])
                    lines.append(
                        f"  lowest observed target probability at position={worst['position']} p={worst['target_probability']:.6f}"
                    )
                return lines
            if tensor.startswith("activation stage "):
                try:
                    stage = int(tensor.rsplit(" ", 1)[1])
                except ValueError:
                    return [f"  cannot parse activation source {tensor!r}"]
                values = [
                    value
                    for token in snapshot["tokens"]
                    if stage < len(token["stage_values"])
                    for value in token["stage_values"][stage]
                ]
                gradients = [
                    value
                    for token in snapshot["tokens"]
                    if stage < len(token["stage_gradients"])
                    for value in token["stage_gradients"][stage]
                ]
                if not values:
                    return [f"  activation stage {stage} is not present in the recorded snapshot"]
                zero_fraction = sum(abs(value) < 1e-3 for value in values) / len(values)
                return [
                    f"  observed tokens={len(snapshot['tokens'])} values={len(values)} A-rms={vector_stats(values)['rms']:.6e} sparsity(|x|<1e-3)={zero_fraction:.3%}",
                    f"  A p10/p50/p90={percentile(values, 0.1):+.4e}/{percentile(values, 0.5):+.4e}/{percentile(values, 0.9):+.4e} G-rms={vector_stats(gradients)['rms']:.4e}",
                    "  projection is a pooled statistic over observed token positions/channels; it is not an individual neuron causal attribution",
                ]
            if tensor.startswith("attention head "):
                try:
                    head = int(tensor.rsplit(" ", 1)[1])
                    layer = event.get("layer", 0) if event else self.current_layer
                    probabilities = snapshot["last"]["attention_probabilities"][layer][head]
                    logits = snapshot["last"]["attention_logits"][layer][head]
                    gradients = snapshot["last"]["attention_gradients"][layer][head]
                except (ValueError, IndexError, KeyError, TypeError):
                    return [f"  attention source {tensor!r} is not present in the retained snapshot"]
                entropy = -sum(value * math.log(max(value, 1e-12)) for value in probabilities)
                effective = math.exp(entropy)
                lines = [
                    f"  layer={layer} head={head} token-position={snapshot['last']['position']} context={len(probabilities)} entropy={entropy:.6f} nats effective-context={effective:.3f}",
                    f"  P={['%.6f' % value for value in probabilities]}",
                    f"  QK/sqrt(d)={['%+.6f' % value for value in logits]}",
                    f"  pre-Adam dLoss/dP={['%+.6e' % value for value in gradients]}",
                ]
                token_events = snapshot["tokens"]
                if token_events:
                    lines.append(f"  event snapshot includes {len(token_events)} actual token forwards; last token={token_events[-1]['token_id']} target={token_events[-1]['target_id']}")
                return lines
            return [f"  no tensor summary for {tensor}; this source is not a parameter matrix"]
        weight, delta, gradient = stats["weight"], stats["delta"], stats["gradient"]
        lines = [
            f"  W mean={weight['mean']:+.6e} std={weight['std']:.3e} p10/p50/p90={weight['p10']:+.3e}/{weight['p50']:+.3e}/{weight['p90']:+.3e}",
            f"  dW mean={delta['mean']:+.6e} rms={delta['rms']:.3e} gradient rms={gradient['rms']:.3e} count={stats['parameter_count']}",
            f"  d2W rms={stats['acceleration']['rms']:.3e} sign flips={stats['sign_flips']} cumulative path={stats['cumulative_path']:.3e}",
            f"  Adam m rms={stats['adam_m']['rms']:.3e} v rms={stats['adam_v']['rms']:.3e}; LR={snapshot['learning_rate']:.6g}",
        ]
        matching = [
            (key, value)
            for key, value in snapshot["weight_samples"].items()
            if key.startswith(tensor + "[")
        ]
        if matching:
            key, value = matching[0]
            lines.append(f"  sampled scalar {key}: current={value['value']:+.7f} delta={value['delta']:+.3e} (sample, not whole tensor)")
        return lines

    def _inspector_lines(self, snapshot):
        sampled_scalars = sum(
            len(sample["rows"]) * len(sample["columns"])
            for sample in snapshot["forward_weights"].values()
        )
        history_limit = self.collector.history.maxlen or len(self.collector.history)
        max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if sys.platform.startswith("linux") else None
        rss_text = f"max-RSS={max_rss}KB" if max_rss is not None else "max-RSS unavailable"
        lines = [
            f"OBSERVATORY | updates={self.updates_observed} events={self.event_engine.count}/{self.event_engine.capacity} "
            f"event-analysis={self.event_analysis_ms:.2f}ms raster={self.render_time_ms:.2f}ms/{self.render_count} frames",
            f"  history={len(self.collector.history)}/{history_limit} updates | sampled W scalars={sampled_scalars}/{len(self.collector.params)} "
            f"({sampled_scalars / max(len(self.collector.params), 1):.1%}) | {rss_text} | GPU=N/A (pure-Python CPU model)",
            "  collector is synchronous: dropped updates=0; replayed JSONL contains event payloads, not reconstructed model snapshots",
        ]
        if self.events_this_update:
            events = ", ".join(f"{event['event_id']}:{event['kind']}" for event in self.events_this_update[:3])
            lines.append(f"  NEW CANDIDATE(S) at update {snapshot['step']}: {events}")
        recent = self.event_engine.recent(5)
        if not recent:
            lines.append(
                f"  No event crossed robust threshold z={self.event_engine.threshold:.1f}; "
                f"warm-up={self.event_engine.warmup}, window={self.event_engine.window}."
            )
        else:
            lines.append("  TIMELINE " + " | ".join(
                f"{item['event_id']}@{item['step']} {self.EVENT_MARKS.get(item['kind'], 'EV')} {item['tensor']} z={item.get('robust_score', 0):+.1f}"
                for item in recent
            ))

        event = self._selected_event()
        if self.inspect_open and event:
            lines.extend([
                f"  SELECTED {event['event_id']} | {event['kind']} | update {event['step']} | layer={event.get('layer')} | tensor={event['tensor']}",
                f"  {event['metric']}={event['value']} direction={event['direction']} robust-z={event.get('robust_score')} threshold={event.get('threshold')}",
                f"  baseline median={event.get('baseline_median')} MAD-scale={event.get('baseline_mad_scale')} n={event.get('baseline_samples')} source: {event['source']}",
                f"  classification: {event['classification']}",
            ])
            source = self._source_snapshot(event)
            lines.extend(self._tensor_summary(source, event["tensor"], event))
            if source and source["step"] != snapshot["step"]:
                lines.append(f"  event source is historical update {source['step']}; current scene is update {snapshot['step']} (read-only)")
        elif self.inspect_open:
            tensor_names = list(snapshot["group_stats"])
            if tensor_names:
                selected = tensor_names[self.selected_tensor_index % len(tensor_names)]
                lines.append(f"  SELECTED TENSOR {selected} | no matching event selected")
                lines.extend(self._tensor_summary(snapshot, selected))
        lines.append("Keys: i inspector | j/k select event | t select tensor | ,/. event z threshold | e event marker | r update replay")
        return lines

    def _render_space(self, snapshot, replay=False):
        started = time.perf_counter()
        frame = super()._render_space(snapshot, replay=replay)
        self.render_time_ms = (time.perf_counter() - started) * 1000
        self.render_count += 1
        if self.inspect_open:
            frame += "\n\n" + "\n".join(self._inspector_lines(snapshot))
        else:
            recent = self.event_engine.recent(3)
            summary = " | ".join(
                f"{item['event_id']}@{item['step']} {item['kind']} {item['tensor']}"
                for item in recent
            ) or "none crossed threshold"
            frame += f"\nEVENTS {self.event_engine.count}/{self.event_engine.capacity} | analysis={self.event_analysis_ms:.2f}ms render={self.render_time_ms:.2f}ms | recent: {summary}"
        self.last_frame = frame
        self.last_live_snapshot = snapshot
        return frame

    def _handle_key(self, key):
        if key == "i":
            self.inspect_open = not self.inspect_open
        elif key == "j":
            events = list(self.event_engine.events)
            if events:
                current = next((index for index, event in enumerate(events) if event["event_id"] == self.selected_event_id), len(events) - 1)
                self.selected_event_id = events[max(0, current - 1)]["event_id"]
        elif key == "k":
            events = list(self.event_engine.events)
            if events:
                current = next((index for index, event in enumerate(events) if event["event_id"] == self.selected_event_id), -1)
                self.selected_event_id = events[min(len(events) - 1, current + 1)]["event_id"]
        elif key == "t":
            if self.collector.latest:
                names = list(self.collector.latest["group_stats"])
                self.selected_tensor_index = (self.selected_tensor_index + 1) % max(len(names), 1)
        elif key == ",":
            self.event_engine.threshold = max(1.0, self.event_engine.threshold - 0.5)
        elif key == ".":
            self.event_engine.threshold += 0.5
        elif key == "e":
            self.event_overlay = not getattr(self, "event_overlay", True)
        else:
            super()._handle_key(key)

    def update(self, snapshot):
        if snapshot is not None and snapshot["step"] != self.updates_observed:
            started = time.perf_counter()
            self.events_this_update = self.event_engine.observe(snapshot)
            self.event_analysis_ms = (time.perf_counter() - started) * 1000
            self.updates_observed += 1
            if self.events_this_update and self.selected_event_id is None:
                self.selected_event_id = self.events_this_update[-1]["event_id"]
        super().update(snapshot)

class SpaceRasterizer:
    """Small deterministic 3D ASCII rasterizer with perspective and a depth buffer."""

    def __init__(self, width, height, yaw=0.35, pitch=0.42, zoom=1.0, perspective=True):
        self.width = width
        self.height = height
        self.yaw = yaw
        self.pitch = pitch
        self.zoom = zoom
        self.perspective = perspective
        self.camera_distance = 5.2
        self.world_scale = min(width, height) * 0.39 * zoom
        self.chars = [[" "] * width for _ in range(height)]
        self.depth = [[float("inf")] * width for _ in range(height)]

    def project(self, point):
        x, y, z = point
        cosine, sine = math.cos(self.yaw), math.sin(self.yaw)
        rotated_x = x * cosine - y * sine
        rotated_y = x * sine + y * cosine
        cosine, sine = math.cos(self.pitch), math.sin(self.pitch)
        view_y = rotated_y * cosine - z * sine
        view_z = rotated_y * sine + z * cosine
        depth = self.camera_distance - view_z
        if depth <= 0.2:
            return None
        factor = self.camera_distance / depth if self.perspective else 1.0
        screen_x = (self.width - 1) * 0.5 + rotated_x * self.world_scale * factor
        screen_y = (self.height - 1) * 0.5 - view_y * self.world_scale * factor
        return screen_x, screen_y, depth

    def _plot(self, x, y, depth, glyph):
        column, row = round(x), round(y)
        if not (0 <= column < self.width and 0 <= row < self.height):
            return
        if depth <= self.depth[row][column] + 1e-9:
            self.depth[row][column] = depth
            self.chars[row][column] = glyph

    def point(self, world, glyph, radius=0):
        projected = self.project(world)
        if projected is None:
            return
        x, y, depth = projected
        self._plot(x, y, depth, glyph)
        if radius > 0:
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                self._plot(x + dx, y + dy, depth + 1e-4, ".")

    def line(self, start, end, glyph="-", thickness=1, arrow=None):
        first, second = self.project(start), self.project(end)
        if first is None or second is None:
            return
        x0, y0, depth0 = first
        x1, y1, depth1 = second
        distance = max(abs(x1 - x0), abs(y1 - y0))
        samples = max(1, math.ceil(distance * 1.5))
        normal_x, normal_y = y0 - y1, x1 - x0
        normal_length = math.hypot(normal_x, normal_y) or 1.0
        normal_x, normal_y = normal_x / normal_length, normal_y / normal_length
        offsets = (0,) if thickness <= 1 else (-1, 0, 1) if thickness >= 3 else (0,)
        arrow_index = round(samples * 0.5)
        for index in range(samples + 1):
            fraction = index / samples
            x = x0 + (x1 - x0) * fraction
            y = y0 + (y1 - y0) * fraction
            depth = depth0 + (depth1 - depth0) * fraction
            char = arrow if arrow and index == arrow_index else glyph
            for offset in offsets:
                self._plot(x + normal_x * offset, y + normal_y * offset, depth, char)

    @staticmethod
    def _edge(a, b, point):
        return (point[0] - a[0]) * (b[1] - a[1]) - (point[1] - a[1]) * (b[0] - a[0])

    def triangle(self, first, second, third, glyph):
        vertices = [self.project(first), self.project(second), self.project(third)]
        if any(vertex is None for vertex in vertices):
            return
        a, b, c = vertices
        area = self._edge(a, b, c)
        if abs(area) < 1e-9:
            return
        min_x = max(0, math.floor(min(a[0], b[0], c[0])))
        max_x = min(self.width - 1, math.ceil(max(a[0], b[0], c[0])))
        min_y = max(0, math.floor(min(a[1], b[1], c[1])))
        max_y = min(self.height - 1, math.ceil(max(a[1], b[1], c[1])))
        for row in range(min_y, max_y + 1):
            for column in range(min_x, max_x + 1):
                point = (column + 0.5, row + 0.5)
                wa = self._edge(b, c, point) / area
                wb = self._edge(c, a, point) / area
                wc = self._edge(a, b, point) / area
                if wa >= -1e-9 and wb >= -1e-9 and wc >= -1e-9:
                    depth = wa * a[2] + wb * b[2] + wc * c[2]
                    self._plot(column, row, depth, glyph)

    def screen_text(self, x, y, text):
        for offset, glyph in enumerate(text):
            column, row = x + offset, y
            if 0 <= column < self.width and 0 <= row < self.height:
                self.chars[row][column] = glyph

    def lines(self):
        return ["".join(row).rstrip() for row in self.chars]


def sample_indices(length, count=8):
    if length <= count:
        return list(range(length))
    return sorted({round(index * (length - 1) / (count - 1)) for index in range(count)})


class LivingSpaceRenderer:
    MODES = (
        "universe", "fabric", "morphogenesis", "resonance",
        "memory_field", "constellation", "topography",
    )

    def __init__(
        self,
        collector,
        token_chars,
        total_steps,
        mode="universe",
        view="space",
        projection="perspective",
        yaw=0.35,
        pitch=0.42,
        zoom=1.0,
        refresh_every=1,
        speed=1.0,
        threshold=0.25,
        blink_strength=0.5,
        smoothing=0.3,
        scale_mode="adaptive",
        charset="ascii",
        blink=True,
        color=True,
        reduced_motion=False,
    ):
        self.collector = collector
        self.token_chars = token_chars
        self.total_steps = total_steps
        self.mode = mode
        self.view = view
        self.projection = projection
        self.yaw = yaw
        self.pitch = pitch
        self.zoom = zoom
        self.refresh_every = refresh_every
        self.speed = speed
        self.threshold = threshold
        self.blink_strength = blink_strength
        self.scale_mode = scale_mode
        self.charset = charset
        self.blink = blink
        self.color = color and sys.stdout.isatty()
        self.reduced_motion = reduced_motion
        self.keyboard = TerminalKeyboard()
        self.enabled = True
        self.paused = False
        self.details = True
        self.tty = sys.stdout.isatty() and sys.stdin.isatty()
        self.started = time.perf_counter()
        self.last_rendered_step = 0
        self.current_layer = collector.layer
        self.display_scales = {f"W:{name}": value for name, value in collector.initial_scales.items()}
        self.fixed_scales = dict(self.display_scales)
        self.scale_alpha = 0.12
        self.scale_step = 0
        self.last_raster = None
        self.last_scene_meta = {}
        self.panel_renderer = AsciiRenderer(
            collector,
            token_chars,
            total_steps,
            mode="hybrid",
            refresh_every=refresh_every,
            speed=speed,
            threshold=threshold,
            blink_strength=blink_strength,
            smoothing=smoothing,
            scale_mode=scale_mode,
            charset=charset,
            blink=blink,
            color=color,
            reduced_motion=reduced_motion,
        )

    def _paint(self, text, code):
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def _observe_scales(self, snapshot):
        if snapshot["step"] == self.scale_step:
            return
        last = snapshot["last"]
        observed = {"LOSS": abs(snapshot["loss"] - 3.0)}
        for name, stats in snapshot["group_stats"].items():
            observed[f"W:{name}"] = stats["weight"]["abs_p90"]
            observed[f"D:{name}"] = stats["delta"]["abs_p90"]
            observed[f"G:{name}"] = stats["gradient"]["abs_p90"]
        for stage_index, values in enumerate(last["stage_values"]):
            observed[f"A:{stage_index}"] = vector_stats(values)["abs_p90"]
        for layer_index, layer in enumerate(last["attention_probabilities"]):
            for head_index, values in enumerate(layer):
                observed[f"P:{layer_index}:{head_index}"] = vector_stats(values)["abs_p90"]
        for key, raw in observed.items():
            raw = max(raw, 1e-9)
            if key not in self.display_scales:
                self.display_scales[key] = raw
                self.fixed_scales[key] = raw
            elif self.scale_mode == "adaptive":
                self.display_scales[key] = self.scale_alpha * raw + (1 - self.scale_alpha) * self.display_scales[key]
        self.scale_step = snapshot["step"]

    def _scale(self, key, fallback=1.0):
        scales = self.fixed_scales if self.scale_mode == "fixed" else self.display_scales
        return max(scales.get(key, fallback), 1e-9)

    def _glyph(self, value, scale, negative=None):
        scale = max(scale, 1e-9)
        if abs(value) <= scale * 0.015:
            return "."
        positive = ".:-=+*#%@"
        negative = negative or ",;!~^oxX$"
        index = min(8, int(abs(value) / scale * 8))
        if self.charset == "unicode":
            positive = ".░▒▓█"
            negative = ".▁▂▃▄"
            index = min(4, int(abs(value) / scale * 4))
        return (positive if value >= 0 else negative)[index]

    def _activation_height(self, value, stage_index):
        scale = self._scale(f"A:{stage_index}", max(abs(value), 1e-9))
        return max(-1.5, min(1.5, value / scale)) * 0.42

    def _node_glyph(self, value, scale):
        glyph = self._glyph(value, scale)
        if self.charset == "unicode":
            return "●" if value > scale * 0.5 else "○" if value < -scale * 0.5 else glyph
        return "O" if abs(value) > scale * 0.65 else "o" if abs(value) > scale * 0.2 else glyph

    def _draw_node_lane(self, raster, x, vector, indices, stage_index, y_shift=0.0):
        scale = self._scale(f"A:{stage_index}", vector_stats(vector)["abs_p90"])
        positions = {}
        count = max(len(indices), 1)
        for index, feature in enumerate(indices):
            value = vector[feature]
            y = (0.5 - index / max(count - 1, 1)) * 1.35 + y_shift
            point = (x, y, self._activation_height(value, stage_index))
            raster.point(point, self._node_glyph(value, scale), radius=int(abs(value) / max(scale, 1e-9) > 0.75))
            positions[feature] = point
        return positions

    def _edge_style(self, weight, delta, weight_scale, delta_scale):
        normalized_weight = abs(weight) / max(weight_scale, 1e-9)
        thickness = 1 if normalized_weight < 1.3 else 2 if normalized_weight < 2.5 else 3
        if self.charset == "unicode":
            glyph = "━" if weight >= 0 else "╱"
        else:
            glyph = "=" if weight >= 0 else "~"
        change = abs(delta) / max(delta_scale, 1e-9) * self.blink_strength
        marker = "!" if self.blink and change >= self.threshold else None
        return glyph, thickness, marker

    def _matrix_edges(self, raster, snapshot, name, source_nodes, target_nodes, reverse=False, limit=8):
        sample = snapshot["forward_weights"].get(name)
        if sample is None:
            return
        gradient_sample = snapshot["sampled_gradients"].get(name)
        post_sample = snapshot["post_update_weights"].get(name)
        weight_scale = self._scale(f"W:{name}", 1.0)
        delta_scale = self._scale(f"D:{name}", 1e-9)
        row_offsets = sample_indices(len(sample["rows"]), limit)
        column_offsets = sample_indices(len(sample["columns"]), limit)
        for row_offset in row_offsets:
            row = sample["rows"][row_offset]
            if row not in target_nodes:
                continue
            for column_offset in column_offsets:
                column = sample["columns"][column_offset]
                if column not in source_nodes:
                    continue
                weight = sample["values"][row_offset][column_offset]
                post_weight = post_sample["values"][row_offset][column_offset] if post_sample else weight
                delta = post_weight - weight
                gradient = gradient_sample["values"][row_offset][column_offset] if gradient_sample else 0.0
                start = target_nodes[row] if reverse else source_nodes[column]
                end = source_nodes[column] if reverse else target_nodes[row]
                if reverse:
                    scale = self._scale(f"G:{name}", 1e-9)
                    glyph = "^" if gradient >= 0 else "v"
                    thickness = 1 if abs(gradient) < scale else 2
                    raster.line(start, end, glyph, thickness=thickness, arrow="<")
                else:
                    glyph, thickness, marker = self._edge_style(weight, delta, weight_scale, delta_scale)
                    raster.line(
                        start,
                        end,
                        glyph,
                        thickness=thickness,
                        arrow="›" if self.charset == "unicode" else ">",
                    )
                    if marker:
                        middle = tuple((left + right) * 0.5 for left, right in zip(start, end))
                        raster.point(middle, marker)

    def _draw_tensor_surface(self, raster, snapshot, name, center_x, mode):
        surface = snapshot["surfaces"].get(name)
        if not surface:
            return
        weights, deltas, ema = surface["weight"], surface["delta"], surface["ema_delta"]
        rows, columns = len(weights), len(weights[0])
        weight_scale = self._scale(f"W:{name}", 1.0)
        delta_scale = self._scale(f"D:{name}", 1e-9)
        vertices = []
        for row in range(rows):
            vertex_row = []
            for column in range(columns):
                x = center_x + (column / max(columns - 1, 1) - 0.5) * 0.9
                y = -1.25 + (0.5 - row / max(rows - 1, 1)) * 0.9
                weight_height = max(-1.2, min(1.2, weights[row][column] / weight_scale)) * 0.34
                delta_height = max(-1.2, min(1.2, deltas[row][column] / delta_scale)) * 0.16
                height = weight_height + (delta_height if mode in ("universe", "morphogenesis") else 0.0)
                vertex_row.append((x, y, height))
            vertices.append(vertex_row)

        if mode in ("universe", "morphogenesis", "topography"):
            for row in range(rows - 1):
                for column in range(columns - 1):
                    average = sum((weights[row][column], weights[row + 1][column], weights[row][column + 1], weights[row + 1][column + 1])) / 4
                    average_delta = sum((deltas[row][column], deltas[row + 1][column], deltas[row][column + 1], deltas[row + 1][column + 1])) / 4
                    glyph = self._glyph(average, weight_scale)
                    if mode == "morphogenesis" and abs(average_delta) > delta_scale * 0.35:
                        glyph = "!" if average_delta > 0 else "x"
                    raster.triangle(vertices[row][column], vertices[row + 1][column], vertices[row][column + 1], glyph)
                    raster.triangle(vertices[row + 1][column], vertices[row + 1][column + 1], vertices[row][column + 1], glyph)

        for row in range(rows):
            for column in range(columns - 1):
                value = (weights[row][column] + weights[row][column + 1]) * 0.5
                delta = (deltas[row][column] + deltas[row][column + 1]) * 0.5
                glyph, thickness, marker = self._edge_style(value, delta, weight_scale, delta_scale)
                raster.line(vertices[row][column], vertices[row][column + 1], glyph, thickness=thickness)
                if mode in ("universe", "morphogenesis"):
                    ema_mid = (ema[row][column] + ema[row][column + 1]) * 0.5
                    if abs(ema_mid) > delta_scale * 0.15:
                        raster.line(
                            (vertices[row][column][0], vertices[row][column][1] + 0.025, vertices[row][column][2] + 0.04),
                            (vertices[row][column + 1][0], vertices[row][column + 1][1] + 0.025, vertices[row][column + 1][2] + 0.04),
                            ":",
                        )
        for column in range(columns):
            for row in range(rows - 1):
                value = (weights[row][column] + weights[row + 1][column]) * 0.5
                delta = (deltas[row][column] + deltas[row + 1][column]) * 0.5
                glyph, thickness, marker = self._edge_style(value, delta, weight_scale, delta_scale)
                raster.line(vertices[row][column], vertices[row + 1][column], glyph, thickness=thickness)

    def _draw_attention_field(self, raster, snapshot):
        last = snapshot["last"]
        if self.current_layer >= len(last["attention_probabilities"]):
            return
        heads = last["attention_probabilities"][self.current_layer]
        if not heads:
            return
        probabilities = heads[0]
        count = len(probabilities)
        hub = (-0.12, -0.15, 0.15)
        for position, probability in enumerate(probabilities):
            y = (0.5 - position / max(count - 1, 1)) * 1.15
            source = (-0.12, y, probability * 0.5)
            scale = self._scale(f"P:{self.current_layer}:0", max(probabilities, default=1.0))
            glyph = self._glyph(probability, scale)
            raster.point(source, glyph)
            raster.line(source, hub, "." if probability < scale * 0.5 else "=", thickness=1, arrow="" if self.charset == "ascii" else "›")

    def _draw_token_constellation(self, raster, snapshot):
        tokens = snapshot["tokens"][-16:]
        path = []
        for token in tokens:
            values = token["stage_values"][0]
            thirds = [values[index * len(values) // 3 : (index + 1) * len(values) // 3] for index in range(3)]
            coordinates = [sum(group) / max(len(group), 1) for group in thirds]
            scale = max(self._scale("A:0", vector_stats(values)["abs_p90"]), 1e-9)
            point = tuple(max(-1.0, min(1.0, value / scale)) * 0.85 for value in coordinates)
            path.append((point, token))
        for index in range(1, len(path)):
            raster.line(path[index - 1][0], path[index][0], "." if self.charset == "ascii" else "·", arrow=">" if self.charset == "ascii" else "›")
        for point, token in path:
            values = token["stage_values"][0]
            magnitude = vector_stats(values)["rms"]
            scale = self._scale("A:0", vector_stats(values)["abs_p90"])
            glyph = self._node_glyph(magnitude, scale)
            raster.point(point, glyph, radius=int(magnitude > scale * 0.5))

    def _draw_temporal_trace(self, raster, snapshot):
        key = f"layer{self.current_layer}.attn_wq[0,0]"
        history = []
        for item in self.collector.history:
            sample = item["weight_samples"].get(key)
            if sample:
                history.append((item["step"], sample["value"], sample["delta"]))
        if len(history) < 2:
            return
        values = [item[1] for item in history]
        scale = max(max(abs(value) for value in values), 1e-9)
        path = []
        for index, (step, value, delta) in enumerate(history):
            x = -2.4 + index / max(len(history) - 1, 1) * 4.8
            y = -1.85
            z = max(-1.0, min(1.0, value / scale)) * 0.45
            path.append((x, y, z))
        for index in range(1, len(path)):
            delta = history[index][2]
            raster.line(path[index - 1], path[index], "." if delta == 0 else ":" if delta > 0 else "~")
        raster.point(path[-1], "@" if self.charset == "ascii" else "●", radius=1)

    def _draw_network(self, raster, snapshot, limit=8, gradients=False):
        last = snapshot["last"]
        indices = snapshot["feature_indices"]
        offset = 1 + 5 * self.current_layer
        vectors = last["stage_values"]
        nodes = {
            "embed": self._draw_node_lane(raster, -2.05, vectors[0], indices["attention_inputs"], 0),
            "attention_input": self._draw_node_lane(raster, -1.35, vectors[offset], indices["attention_inputs"], offset),
            "query": self._draw_node_lane(raster, -0.65, last["qkv_values"][self.current_layer]["q"], indices["queries"], offset),
            "context": self._draw_node_lane(raster, 0.05, vectors[offset + 1], indices["attention_inputs"], offset + 1),
            "mlp_input": self._draw_node_lane(raster, 0.68, vectors[offset + 2], indices["mlp_inputs"], offset + 2),
            "mlp_hidden": self._draw_node_lane(raster, 1.38, vectors[offset + 3], indices["mlp_hidden"], offset + 3),
            "mlp_output": self._draw_node_lane(raster, 2.08, vectors[offset + 4], indices["mlp_outputs"], offset + 4),
        }

        embedding_values = snapshot["forward_inputs"]
        input_vectors = [embedding_values["wte"], embedding_values["wpe"]]
        input_points = []
        for index, vector in enumerate(input_vectors):
            level = math.sqrt(sum(value * value for value in vector) / max(len(vector), 1))
            point = (-2.72, 0.26 if index == 0 else -0.26, max(-0.5, min(0.5, level * 4)))
            input_points.append(point)
            raster.point(point, "T" if index == 0 else "P", radius=1)

        for input_name, point, symbol in zip(("wte", "wpe"), input_points, ("T", "P")):
            sample = snapshot["forward_weights"][input_name]
            for column_offset, column in enumerate(sample["columns"]):
                if column not in nodes["embed"]:
                    continue
                weight = sample["values"][0][column_offset]
                scale = self._scale(f"W:{input_name}", 1.0)
                glyph = "=" if weight >= 0 else "~"
                raster.line(point, nodes["embed"][column], glyph, thickness=1)

        for feature in indices["attention_inputs"]:
            if feature in nodes["embed"] and feature in nodes["attention_input"]:
                raster.line(nodes["embed"][feature], nodes["attention_input"][feature], ":")

        self._matrix_edges(
            raster,
            snapshot,
            f"layer{self.current_layer}.attn_wq",
            nodes["attention_input"],
            nodes["query"],
            reverse=gradients,
            limit=limit,
        )

        for feature in indices["attention_inputs"]:
            if feature in nodes["context"] and feature in nodes["mlp_input"]:
                raster.line(nodes["context"][feature], nodes["mlp_input"][feature], ":")

        self._matrix_edges(
            raster,
            snapshot,
            f"layer{self.current_layer}.mlp_fc1",
            nodes["mlp_input"],
            nodes["mlp_hidden"],
            reverse=gradients,
            limit=limit,
        )
        self._matrix_edges(
            raster,
            snapshot,
            f"layer{self.current_layer}.mlp_fc2",
            nodes["mlp_hidden"],
            nodes["mlp_output"],
            reverse=gradients,
            limit=limit,
        )

        probability_values = last["probabilities"]
        output_ids = indices["vocabulary"]
        probability_scale = self._scale(f"P:{self.current_layer}:0", max(probability_values, default=1.0))
        output_nodes = {}
        for index, token_id in enumerate(output_ids):
            probability = probability_values[token_id]
            y = (0.5 - index / max(len(output_ids) - 1, 1)) * 1.35
            point = (2.82, y, max(-0.3, min(0.3, probability / max(probability_scale, 1e-9) * 0.12)))
            output_nodes[token_id] = point
            raster.point(point, self._node_glyph(probability, probability_scale), radius=int(probability > probability_scale * 0.65))
        self._matrix_edges(
            raster,
            snapshot,
            "lm_head",
            nodes["mlp_output"],
            output_nodes,
            reverse=gradients,
            limit=limit,
        )

        self._draw_attention_field(raster, snapshot)
        raster.screen_text(1, 0, "INPUT  EMBED  Q/ATTN  CONTEXT  MLP-RELU  OUTPUT  VOCAB")
        raster.screen_text(1, 1, "T/P------e------q------c------h------o------p   forward signal >>>")
        if gradients:
            raster.screen_text(1, 2, "<--- reverse lines are sampled dLoss/dW, not the weight update itself")

    def _draw_surfaces(self, raster, snapshot):
        surface_names = [
            f"layer{self.current_layer}.attn_wq",
            f"layer{self.current_layer}.mlp_fc1",
            f"layer{self.current_layer}.mlp_fc2",
            "lm_head",
        ]
        for index, name in enumerate(surface_names):
            center_x = -1.8 + index * 1.2
            self._draw_tensor_surface(raster, snapshot, name, center_x, self.mode)

    def _draw_resonance(self, raster, snapshot):
        self._draw_network(raster, snapshot, limit=4, gradients=True)
        last = snapshot["last"]
        stage = 1 + 5 * self.current_layer + 4
        gradients = last["stage_gradients"][stage]
        sample = sample_indices(len(gradients), 8)
        scale = max(vector_stats(gradients)["abs_p90"], 1e-9)
        for index, channel in enumerate(sample):
            start = (2.25, (0.5 - index / max(len(sample) - 1, 1)) * 1.35, 0.0)
            end = (1.45, start[1], max(-0.5, min(0.5, gradients[channel] / scale * 0.35)))
            glyph = "^" if gradients[channel] >= 0 else "v"
            raster.line(start, end, glyph, thickness=1, arrow="<")

    def _draw_scene(self, raster, snapshot):
        if self.mode == "panels":
            return
        draw_surfaces = self.mode in ("universe", "fabric", "morphogenesis", "topography")
        draw_network = self.mode in ("universe", "constellation")
        if draw_surfaces:
            self._draw_surfaces(raster, snapshot)
        if draw_network:
            self._draw_network(raster, snapshot, limit=4 if self.mode in ("universe", "constellation") else 6)
        if self.mode in ("universe", "constellation"):
            self._draw_token_constellation(raster, snapshot)
        if self.mode in ("universe", "morphogenesis"):
            self._draw_temporal_trace(raster, snapshot)
        if self.mode == "resonance":
            self._draw_resonance(raster, snapshot)
        if self.mode == "memory_field":
            self._draw_temporal_trace(raster, snapshot)
        raster.screen_text(1, 0, "NEURAL LIVING SPACE  |  fixed topology; projected height and layout are visual mappings")
        raster.screen_text(1, 1, "surface height = normalized block-mean W + update delta; moving nodes = observed activations")

    def _render_space(self, snapshot, replay=False):
        columns, terminal_rows = shutil.get_terminal_size((100, 34))
        width = max(60, min(columns, 140))
        height = max(16, min(terminal_rows - 7, 42))
        raster = SpaceRasterizer(
            width,
            height,
            yaw=self.yaw,
            pitch=self.pitch,
            zoom=self.zoom,
            perspective=self.projection == "perspective",
        )
        if self.view == "space":
            self._draw_scene(raster, snapshot)
        self.last_raster = raster
        elapsed = max(time.perf_counter() - self.started, 1e-9)
        status = "RECORDED FRAME" if replay else "PAUSED" if self.paused else "LIVE UPDATE"
        lines = [
            f"NEURAL UNIVERSE | {status} {snapshot['step']}/{self.total_steps} | {self.mode} | L{self.current_layer} | {self.projection}",
            f"loss={snapshot['loss']:.5f} lr={snapshot['learning_rate']:.4g} updates/s={snapshot['step'] / elapsed:.1f} history={len(self.collector.history)}",
            f"scale={self.scale_mode} glyph p90 | yaw={self.yaw:+.2f} pitch={self.pitch:+.2f} zoom={self.zoom:.2f} | no synthetic frames",
            f"tokens={len(snapshot['tokens'])} actual forward positions | update={snapshot['update_count']} | EMA alpha={self.collector.smoothing:.2f} (view only)",
        ]
        if self.view == "panels":
            self.panel_renderer._observe_scales(snapshot)
            lines.extend(self.panel_renderer.render(snapshot, replay=replay).splitlines())
        else:
            lines.extend(raster.lines())
            lines.extend([
                "",
                "Wires: pre-Adam sampled W; reverse storm: sampled dLoss/dW; surfaces: post-Adam block-mean W/dW; nodes: pre-Adam activation.",
                "Layout is fixed topology; z-height/point displacement are projections, not physical coordinates or topology changes.",
                "Keys: p pause | m mode | v panels/space | a/d yaw | w/s pitch | +/- zoom | f projection | c charset | b blink | [/] threshold | r replay | q hide",
            ])
        if not self.details:
            lines = lines[:3] + lines[-2:]
        return "\n".join(lines)

    def _write(self, frame):
        sys.stdout.write("\033[H\033[J" + frame)
        sys.stdout.flush()

    def _handle_key(self, key):
        if key in ("p", " "):
            self.paused = not self.paused
        elif key == "m":
            self.mode = self.MODES[(self.MODES.index(self.mode) + 1) % len(self.MODES)]
        elif key == "v":
            self.view = "panels" if self.view == "space" else "space"
        elif key == "a":
            self.yaw -= 0.12
        elif key == "d":
            self.yaw += 0.12
        elif key == "w":
            self.pitch = min(1.2, self.pitch + 0.08)
        elif key == "s":
            self.pitch = max(-1.2, self.pitch - 0.08)
        elif key in ("+", "="):
            self.zoom = min(2.5, self.zoom * 1.1)
        elif key == "-":
            self.zoom = max(0.4, self.zoom / 1.1)
        elif key == "f":
            self.projection = "orthographic" if self.projection == "perspective" else "perspective"
        elif key == "c":
            self.charset = "unicode" if self.charset == "ascii" else "ascii"
        elif key == "b":
            self.blink = not self.blink
        elif key == "[":
            self.threshold = max(0.0, self.threshold - 0.05)
        elif key == "]":
            self.threshold = min(1.0, self.threshold + 0.05)
        elif key == "l":
            self.current_layer = (self.current_layer + 1) % max(snapshot_layers(self.collector.latest), 1)
        elif key == "r":
            self._replay()
        elif key == "q":
            self.enabled = False
        self.panel_renderer.mode = "hybrid"
        self.panel_renderer.threshold = self.threshold
        self.panel_renderer.scale_mode = self.scale_mode
        self.panel_renderer.charset = self.charset
        self.panel_renderer.blink = self.blink

    def _replay(self):
        if self.reduced_motion:
            return
        for snapshot in list(self.collector.history)[-16:]:
            self._write(self._render_space(snapshot, replay=True))
            time.sleep(0.04 / self.speed)

    def update(self, snapshot):
        if snapshot is None:
            return
        self._observe_scales(snapshot)
        if not self.enabled or not self.tty:
            return
        if snapshot["step"] % self.refresh_every == 0:
            self._write(self._render_space(snapshot))
            self.last_rendered_step = snapshot["step"]
            if not self.reduced_motion:
                time.sleep(0.01 / self.speed)
        key = self.keyboard.poll()
        if key:
            self._handle_key(key)
        while self.paused and self.enabled:
            self._write(self._render_space(snapshot))
            time.sleep(0.08)
            key = self.keyboard.poll()
            if key:
                self._handle_key(key)

    def finish(self):
        if self.collector.latest is None or not self.enabled:
            return
        if not self.tty:
            print(self._render_space(self.collector.latest))
        elif self.last_rendered_step != self.collector.latest["step"]:
            self._write(self._render_space(self.collector.latest))


class NeuralObservatoryRenderer(NeuralObservatoryRendererMixin, LivingSpaceRenderer):
    pass

