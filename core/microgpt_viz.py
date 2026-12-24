"""Collect actual microGPT state and render it as a live terminal diagram."""

from collections import deque
import math
import os
import select
import sys
import time

try:
    import termios
    import tty
except ImportError:
    termios = None
    tty = None


class StateCollector:
    """Keep bounded snapshots of observed values, gradients, and updates."""

    def __init__(self, state_dict, params, layer=0, history_size=160):
        self.state_dict = state_dict
        self.params = params
        self.layer = layer
        self.groups = {
            name: [parameter for row in matrix for parameter in row]
            for name, matrix in state_dict.items()
        }
        self.previous_weights = {
            name: [parameter.data for parameter in group]
            for name, group in self.groups.items()
        }
        self.history = deque(maxlen=history_size)
        self.forward = None
        self.prediction = None
        self.pending_backward = None
        self.latest = None

    def capture_forward(
        self,
        token_id,
        position,
        activation_stages,
        qkv_stages,
        logits,
        attention_logits,
        attention_probabilities,
    ):
        self.forward = {
            "token_id": token_id,
            "position": position,
            "activation_stages": activation_stages,
            "qkv_stages": qkv_stages,
            "logits": logits,
            "attention_logits": attention_logits,
            "attention_probabilities": attention_probabilities,
        }
        self.prediction = None

    def capture_prediction(self, target_id, probabilities):
        self.prediction = {"target_id": target_id, "probabilities": probabilities}

    @staticmethod
    def _rms(values):
        if not values:
            return 0.0
        return math.sqrt(sum(value * value for value in values) / len(values))

    def capture_backward(self, loss, learning_rate):
        if self.forward is None:
            return
        activation_nodes = self.forward["activation_stages"]
        qkv_nodes = self.forward["qkv_stages"]
        attention_logits = self.forward["attention_logits"]
        attention_probabilities = self.forward["attention_probabilities"]
        self.pending_backward = {
            "loss": loss.data,
            "learning_rate": learning_rate,
            "gradient_rms": {
                name: self._rms([parameter.grad for parameter in group])
                for name, group in self.groups.items()
            },
            "activation_values": [[node.data for node in stage] for stage in activation_nodes],
            "activation_gradients": [[node.grad for node in stage] for stage in activation_nodes],
            "qkv_values": [
                {key: [node.data for node in vector] for key, vector in stage.items()}
                for stage in qkv_nodes
            ],
            "qkv_gradients": [
                {key: [node.grad for node in vector] for key, vector in stage.items()}
                for stage in qkv_nodes
            ],
            "attention_logits": [
                [[node.data for node in head] for head in layer]
                for layer in attention_logits
            ],
            "attention_probabilities": [
                [[node.data for node in head] for head in layer]
                for layer in attention_probabilities
            ],
            "attention_gradients": [
                [[node.grad for node in head] for head in layer]
                for layer in attention_probabilities
            ],
            "probability_values": (
                [node.data for node in self.prediction["probabilities"]]
                if self.prediction
                else []
            ),
            "target_id": self.prediction["target_id"] if self.prediction else None,
        }

    def finish_update(self, step, adam_m=None, adam_v=None):
        # The shared training loop passes the Adam moments; this compact view does not draw them.
        if self.pending_backward is None:
            return None

        group_stats = {}
        weight_samples = {}
        current_weights = {}
        for name, group in self.groups.items():
            current = [parameter.data for parameter in group]
            current_weights[name] = current
            previous = self.previous_weights[name]
            deltas = [value - old for value, old in zip(current, previous)]
            group_stats[name] = {
                "weight_rms": self._rms(current),
                "delta_rms": self._rms(deltas),
                "gradient_rms": self.pending_backward["gradient_rms"][name],
                "mean_delta": sum(deltas) / len(deltas),
                "max_abs_delta": max((abs(value) for value in deltas), default=0.0),
                "parameter_count": len(group),
            }
            matrix = self.state_dict[name]
            coordinates = {
                (0, 0),
                (len(matrix) // 2, len(matrix[0]) // 2),
                (len(matrix) - 1, len(matrix[0]) - 1),
            }
            for row, column in coordinates:
                sample_key = f"{name}[{row},{column}]"
                weight_samples[sample_key] = {
                    "value": matrix[row][column].data,
                    "delta": matrix[row][column].data - self._previous_matrix_value(name, row, column),
                }

        token_id = self.forward["token_id"]
        position = self.forward["position"]
        probabilities = self.pending_backward["probability_values"]
        predicted_id = max(range(len(probabilities)), key=probabilities.__getitem__) if probabilities else 0
        for name, row in (("wte", token_id), ("wpe", position), ("lm_head", predicted_id)):
            sample_key = f"{name}[{row},0]"
            parameter = self.state_dict[name][row][0]
            previous = self._previous_matrix_value(name, row, 0)
            weight_samples[sample_key] = {
                "value": parameter.data,
                "delta": parameter.data - previous,
            }

        snapshot = {
            "step": step,
            "loss": self.pending_backward["loss"],
            "learning_rate": self.pending_backward["learning_rate"],
            "token_id": token_id,
            "position": position,
            "target_id": self.pending_backward["target_id"],
            "predicted_id": predicted_id,
            "probabilities": self.pending_backward["probability_values"],
            "activation_values": self.pending_backward["activation_values"],
            "activation_gradients": self.pending_backward["activation_gradients"],
            "qkv_values": self.pending_backward["qkv_values"],
            "qkv_gradients": self.pending_backward["qkv_gradients"],
            "attention_logits": self.pending_backward["attention_logits"],
            "attention_probabilities": self.pending_backward["attention_probabilities"],
            "attention_gradients": self.pending_backward["attention_gradients"],
            "group_stats": group_stats,
            "weight_samples": weight_samples,
            "surface_values": self._sample_matrix(f"layer{self.layer}.attn_wq"),
            "surface_deltas": self._sample_delta_matrix(f"layer{self.layer}.attn_wq"),
        }
        self.previous_weights.update(current_weights)
        self.latest = snapshot
        self.history.append(snapshot)
        self.forward = None
        self.prediction = None
        self.pending_backward = None
        return snapshot

    def _previous_matrix_value(self, name, row, column):
        matrix = self.state_dict[name]
        flat_index = sum(len(previous_row) for previous_row in matrix[:row]) + column
        return self.previous_weights[name][flat_index]

    def _sample_matrix(self, name, size=16):
        if name not in self.state_dict:
            return []
        matrix = self.state_dict[name]
        rows, columns = len(matrix), len(matrix[0])
        sample_rows = min(size, rows)
        sample_columns = min(size, columns)
        row_ids = [round(index * (rows - 1) / max(sample_rows - 1, 1)) for index in range(sample_rows)]
        column_ids = [round(index * (columns - 1) / max(sample_columns - 1, 1)) for index in range(sample_columns)]
        return [[matrix[row][column].data for column in column_ids] for row in row_ids]

    def _sample_delta_matrix(self, name, size=16):
        if name not in self.state_dict:
            return []
        matrix = self.state_dict[name]
        rows, columns = len(matrix), len(matrix[0])
        sample_rows = min(size, rows)
        sample_columns = min(size, columns)
        row_ids = [round(index * (rows - 1) / max(sample_rows - 1, 1)) for index in range(sample_rows)]
        column_ids = [round(index * (columns - 1) / max(sample_columns - 1, 1)) for index in range(sample_columns)]
        return [
            [
                matrix[row][column].data - self._previous_matrix_value(name, row, column)
                for column in column_ids
            ]
            for row in row_ids
        ]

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


class AsciiRenderer:
    MODES = (
        "hybrid",
        "topology",
        "weights",
        "gradients",
        "activations",
        "attention",
        "surface",
        "trace",
        "rain",
    )
    POSITIVE = ".:-=+*#%@"
    NEGATIVE = ",;!~^oxX$"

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
        blink=True,
        color=True,
    ):
        self.collector = collector
        self.token_chars = token_chars
        self.total_steps = total_steps
        self.mode = mode
        self.refresh_every = refresh_every
        self.speed = speed
        self.threshold = threshold
        self.blink_strength = blink_strength
        self.blink = blink
        self.color = color and sys.stdout.isatty()
        self.keyboard = TerminalKeyboard()
        self.enabled = True
        self.paused = False
        self.details = True
        self.surface_size = 8
        self.started = time.perf_counter()
        self.last_rendered_step = 0
        self.tty = sys.stdout.isatty() and sys.stdin.isatty()
        self.layer = collector.layer

    def _paint(self, text, code):
        if not self.color:
            return text
        return f"\033[{code}m{text}\033[0m"

    @staticmethod
    def _rms(values):
        return math.sqrt(sum(value * value for value in values) / len(values)) if values else 0.0

    def _density(self, value, scale):
        if not scale or abs(value) < scale * 0.035:
            return "."
        index = min(8, int(abs(value) / scale * 8))
        glyphs = self.POSITIVE if value >= 0 else self.NEGATIVE
        return glyphs[index]

    def _latest_attention(self, snapshot):
        layers = snapshot["attention_probabilities"]
        return layers[self.layer] if self.layer < len(layers) else []

    def _sample(self, snapshot, name, row=0, column=0):
        return snapshot["weight_samples"].get(f"{name}[{row},{column}]", {"value": 0.0, "delta": 0.0})

    def _topology(self, snapshot):
        token = self.token_chars[snapshot["token_id"]] if snapshot["token_id"] < len(self.token_chars) else "BOS"
        predicted = snapshot["probabilities"]
        predicted_id = max(range(len(predicted)), key=predicted.__getitem__) if predicted else 0
        output = self.token_chars[predicted_id] if predicted_id < len(self.token_chars) else "BOS"
        target_id = snapshot["target_id"]
        target = self.token_chars[target_id] if target_id is not None and target_id < len(self.token_chars) else "BOS"
        attention = self._latest_attention(snapshot)
        attention_peak = max((max(head, default=0.0) for head in attention), default=0.0)
        max_weight = max((stats["weight_rms"] for stats in snapshot["group_stats"].values()), default=1.0)
        edges = [
            (f"wte[{snapshot['token_id']},0]", self._sample(snapshot, "wte", snapshot["token_id"], 0)),
            (f"wpe[{snapshot['position']},0]", self._sample(snapshot, "wpe", snapshot["position"], 0)),
            ("attn_wq[0,0]", self._sample(snapshot, f"layer{self.layer}.attn_wq")),
            ("attn_wo[0,0]", self._sample(snapshot, f"layer{self.layer}.attn_wo")),
            ("mlp_fc1[0,0]", self._sample(snapshot, f"layer{self.layer}.mlp_fc1")),
            ("mlp_fc2[0,0]", self._sample(snapshot, f"layer{self.layer}.mlp_fc2")),
            (f"lm_head[{predicted_id},0]", self._sample(snapshot, "lm_head", predicted_id, 0)),
        ]
        node_values = snapshot["activation_values"]
        node_scale = max((abs(value) for stage in node_values for value in stage), default=1.0)
        embedding_mark = self._density(node_values[0][0], node_scale) if node_values and node_values[0] else "."
        mlp_mark = self._density(node_values[-1][0], node_scale) if node_values and node_values[-1] else "."
        qkv = snapshot["qkv_values"]
        query = qkv[self.layer]["q"][0] if self.layer < len(qkv) and qkv[self.layer]["q"] else 0.0
        query_mark = self._density(query, max((abs(value) for value in qkv[self.layer]["q"]), default=1.0)) if self.layer < len(qkv) else "."
        output_probability = predicted[predicted_id] if predicted else 0.0
        output_mark = self._density(output_probability, 1.0)
        diagram = (
            f"[{token}:{snapshot['position']}] {embedding_mark}=> [EMBED] {query_mark}=> [Q/K/V] "
            f"--attn {attention_peak:.2f}--> [CTX] {mlp_mark}=> [MLP] "
            f"{output_mark}=> [OUT:{output}]"
        )
        lines = [
            "FORWARD: token -> embedding -> attention -> MLP -> logits",
            f"  observed prediction={output!r} target={target!r} confidence={output_probability:.3f}",
            diagram,
        ]
        lines.append("Observed connections (glyph density follows |weight|; ! marks a threshold-crossing delta):")
        edge_parts = []
        for name, sample in edges:
            value, delta = sample["value"], sample["delta"]
            level = 1 + min(4, round(abs(value) / max(max_weight, 1e-12) * 4))
            pattern = ("=" if value >= 0 else "~") * level
            max_delta = max((abs(item["delta"]) for item in snapshot["weight_samples"].values()), default=0.0)
            emphasis = abs(delta) / max_delta * self.blink_strength if max_delta else 0.0
            changed = self.blink and emphasis >= self.threshold
            marker = "!" * (1 + round(emphasis * 2)) if changed else " "
            pattern = self._paint(pattern, "32" if value >= 0 else "31")
            edge_parts.append(f"{name} {pattern}{marker} W={value:+.3f} dW={delta:+.2e}")
        lines.extend(f"  {part}" for part in edge_parts)
        return lines

    def _activation_panel(self, snapshot):
        lines = ["ACTIVATIONS: actual last-token forward values; post-RMSNorm embedding and post-layer vectors"]
        for stage_index, (values, gradients) in enumerate(zip(snapshot["activation_values"], snapshot["activation_gradients"])):
            value_scale = max((abs(value) for value in values), default=1.0)
            grad_scale = max((abs(value) for value in gradients), default=1.0)
            name = "EMBED" if stage_index == 0 else f"L{stage_index - 1} OUT"
            value_map = "".join(self._density(value, value_scale) for value in values)
            grad_map = "".join(self._density(value, grad_scale) for value in gradients)
            lines.append(f"  {name:7} A [{value_map}] max={max((abs(x) for x in values), default=0.0):.3f}")
            lines.append(f"  {'BACKWARD':7} G [{grad_map}] rms={self._rms(gradients):.2e}")
        qkv = snapshot["qkv_values"]
        if self.layer < len(qkv):
            for name in ("q", "k", "v"):
                values = qkv[self.layer][name]
                scale = max((abs(value) for value in values), default=1.0)
                lines.append(f"  {name.upper():7} [{''.join(self._density(value, scale) for value in values)}]")
        return lines

    def _attention_panel(self, snapshot):
        lines = ["ATTENTION: last-token QK/sqrt(d) logits and softmax probabilities; dP is pre-update dLoss/dProbability"]
        logits = snapshot["attention_logits"]
        probabilities = snapshot["attention_probabilities"]
        gradients = snapshot["attention_gradients"]
        if self.layer >= len(probabilities):
            return lines + ["  selected layer has no recorded attention"]
        for head_index, values in enumerate(probabilities[self.layer]):
            score_line = "".join(self._density(value, max(values, default=1.0)) for value in values)
            raw = logits[self.layer][head_index]
            grad = gradients[self.layer][head_index]
            grad_scale = max((abs(value) for value in grad), default=1.0)
            grad_line = "".join(self._density(value, grad_scale) for value in grad)
            lines.append(f"  H{head_index} P [{score_line}] sum={sum(values):.3f}")
            lines.append(f"     QK [{''.join(self._density(value, max((abs(x) for x in raw), default=1.0)) for value in raw)}] dP [{grad_line}]")
        return lines

    def _weight_panel(self, snapshot):
        lines = ["WEIGHT UPDATE: W/dW are post-Adam; dW compares with previous update (or initialization), G is pre-Adam"]
        for name, stats in snapshot["group_stats"].items():
            compact = name.replace(f"layer{self.layer}.", "L*." )
            delta = stats["mean_delta"]
            tint = "32" if delta > 0 else "31" if delta < 0 else "0"
            row = f"  {compact:20} W={stats['weight_rms']:.3e} dW={stats['delta_rms']:.2e} mean={delta:+.2e} G={stats['gradient_rms']:.2e}"
            lines.append(self._paint(row, tint))
        return lines

    def _gradient_panel(self, snapshot):
        gradients = snapshot["activation_gradients"][-1] if snapshot["activation_gradients"] else []
        scale = max((abs(value) for value in gradients), default=1.0)
        wave = "".join("^" if value > 0 else "v" if value < 0 else "." for value in gradients)
        intensity = "".join(self._density(value, scale) for value in gradients)
        lines = ["GRADIENT WAVE: backward direction only; ^ positive, v negative, density is |gradient|"]
        lines.append(f"  LOGITS <- MLP <- ATTENTION <- EMBED  {wave}")
        lines.append(f"  dLoss/dActivation                 [{intensity}]")
        qkv_gradients = snapshot["qkv_gradients"]
        if self.layer < len(qkv_gradients):
            for name in ("q", "k", "v"):
                values = qkv_gradients[self.layer][name]
                scale = max((abs(value) for value in values), default=1.0)
                signs = "".join("^" if value > 0 else "v" if value < 0 else "." for value in values)
                lines.append(f"  d{name.upper():3} [{signs}] density [{''.join(self._density(value, scale) for value in values)}]")
        for name, stats in snapshot["group_stats"].items():
            lines.append(f"  dLoss/d{name:18} rms={stats['gradient_rms']:.3e}")
        return lines

    def _surface_panel(self, snapshot):
        values = snapshot["surface_values"]
        deltas = snapshot["surface_deltas"]
        if not values:
            return ["TENSOR SURFACE: selected attention matrix unavailable"]
        size = min(self.surface_size, len(values), len(values[0]))
        rows = [round(index * (len(values) - 1) / max(size - 1, 1)) for index in range(size)]
        columns = [round(index * (len(values[0]) - 1) / max(size - 1, 1)) for index in range(size)]
        weight_scale = max((abs(value) for row in values for value in row), default=1.0)
        delta_scale = max((abs(value) for row in deltas for value in row), default=1.0)
        lines = [f"TENSOR SURFACE: layer{self.layer}.attn_wq sampled {size}x{size}; W sign/density then dW texture"]
        for row in rows:
            weight_row = "".join(self._density(values[row][column], weight_scale) for column in columns)
            delta_row = "".join(self._density(deltas[row][column], delta_scale) for column in columns)
            lines.append(f"  W {weight_row}   dW {delta_row}")
        lines.append("  W uses sign-specific glyph families; dW is the actual last-update delta, not interpolation.")
        return lines

    def _trace_panel(self, snapshot):
        history = list(self.collector.history)
        width, height = 48, 7
        selected = history[-width:]
        if not selected:
            return ["TEMPORAL TRACE: waiting for first update"]
        delta_history = []
        for item in selected:
            total_parameters = sum(stat["parameter_count"] for stat in item["group_stats"].values())
            squared_delta = sum(
                stat["parameter_count"] * stat["delta_rms"] ** 2
                for stat in item["group_stats"].values()
            )
            delta_history.append(math.sqrt(squared_delta / total_parameters))
        series = [([item["loss"] for item in selected], "L"), (delta_history, "d")]
        lines = ["TEMPORAL TRACE: observed update snapshots (L=loss, d=global parameter RMS delta)"]
        for values, marker in series:
            low, high = min(values), max(values)
            if low == high:
                high = low + max(abs(low) * 0.05, 1e-6)
            grid = [[" "] * width for _ in range(height)]
            for index, value in enumerate(values):
                column = round(index * (width - 1) / max(len(values) - 1, 1))
                row = round((high - value) / (high - low) * (height - 1))
                grid[max(0, min(height - 1, row))][column] = marker
            lines.extend(f"  {''.join(row)}" for row in grid)
            lines.append(f"  {low:.3e} .. {high:.3e}")
        return lines

    def _rain_panel(self, snapshot):
        key = f"layer{self.layer}.attn_wq[0,0]"
        lines = [f"MATRIX RAIN: temporal samples of actual {key}; each row is an optimizer update"]
        for item in list(self.collector.history)[-12:]:
            sample = item["weight_samples"].get(key)
            if sample:
                value = sample["value"]
                delta = sample["delta"]
                lines.append(f"  {item['step']:5} {self._density(value, 0.2)} W={value:+.4f} dW={delta:+.2e}")
        return lines

    def render(self, snapshot, replay=False):
        elapsed = max(time.perf_counter() - self.started, 1e-9)
        rate = snapshot["step"] / elapsed
        status = "PAUSED" if self.paused else "LIVE"
        if replay:
            status = "HISTORY REPLAY (observed frames)"
        lines = [
            f"microGPT LIVE | {status} | step {snapshot['step']}/{self.total_steps} | mode={self.mode} | layer={self.layer}",
            f"loss={snapshot['loss']:.5f} lr={snapshot['learning_rate']:.5g} updates/s={rate:.1f} params={len(self.collector.params)}",
            f"threshold={self.threshold:.2f} blink={'on' if self.blink else 'off'}:{self.blink_strength:.2f} speed={self.speed:.2f}x history={len(self.collector.history)}",
            "phase: activation/attention = last-token forward before Adam; G = pre-Adam; W/dW = post-Adam; no interpolation",
        ]
        panels = {
            "topology": self._topology,
            "activations": self._activation_panel,
            "attention": self._attention_panel,
            "weights": self._weight_panel,
            "gradients": self._gradient_panel,
            "surface": self._surface_panel,
            "trace": self._trace_panel,
            "rain": self._rain_panel,
        }
        selected = panels if self.mode == "hybrid" else {self.mode: panels[self.mode]}
        for name, panel in selected.items():
            lines.append("")
            lines.extend(panel(snapshot))
        lines.extend(
            [
                "",
                "Keys: p pause | m mode | +/- speed | [/] threshold | b blink | ,/. emphasis | l layer | z/x zoom | d details | r replay | q hide (training continues)",
            ]
        )
        if not self.details:
            lines = lines[:3] + lines[-2:]
        return "\n".join(lines)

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
        elif key == "l":
            layer_count = max((len(snapshot["activation_values"]) - 1 for snapshot in self.collector.history), default=0)
            self.layer = (self.layer + 1) % max(layer_count, 1)
            self.collector.layer = self.layer
        elif key == "z":
            self.surface_size = min(16, self.surface_size + 4)
        elif key == "x":
            self.surface_size = max(4, self.surface_size - 4)
        elif key == "d":
            self.details = not self.details
        elif key == "q":
            self.enabled = False
        elif key == "r":
            self._replay()

    def _replay(self):
        frames = list(self.collector.history)[-20:]
        for snapshot in frames:
            sys.stdout.write("\033[2J\033[H" + self.render(snapshot, replay=True))
            sys.stdout.flush()
            time.sleep(0.04 / self.speed)

    def update(self, snapshot):
        if snapshot is None or not self.enabled or not self.tty:
            return
        if snapshot["step"] % self.refresh_every == 0:
            sys.stdout.write("\033[2J\033[H" + self.render(snapshot))
            sys.stdout.flush()
            self.last_rendered_step = snapshot["step"]
            time.sleep(0.01 / self.speed)
        key = self.keyboard.poll()
        if key:
            self._handle_key(key)
        while self.paused and self.enabled:
            sys.stdout.write("\033[2J\033[H" + self.render(snapshot))
            sys.stdout.flush()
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
            sys.stdout.write("\033[2J\033[H" + self.render(self.collector.latest))
            sys.stdout.flush()
