"""Robust, read-only event discovery over observed microGPT update snapshots."""

from collections import defaultdict, deque
import json
import math
import statistics


def robust_location_scale(values):
    """Return median and Gaussian-consistent MAD scale for prior observations."""
    if not values:
        return 0.0, 0.0
    location = statistics.median(values)
    deviations = [abs(value - location) for value in values]
    mad = statistics.median(deviations)
    return location, 1.4826 * mad


def _finite_values(values):
    return all(math.isfinite(value) for value in values)


class EventEngine:
    """Detect candidates only from observed values; baselines exclude current step."""

    def __init__(self, window=32, warmup=8, threshold=5.0, cooldown=3, capacity=256):
        if window < 3 or warmup < 3 or warmup > window:
            raise ValueError("window must be >= warmup >= 3")
        if threshold <= 0 or cooldown < 0 or capacity < 1:
            raise ValueError("threshold/capacity must be positive and cooldown nonnegative")
        self.window = window
        self.warmup = warmup
        self.threshold = threshold
        self.cooldown = cooldown
        self.capacity = capacity
        self.baselines = defaultdict(lambda: deque(maxlen=window))
        self.last_emitted = {}
        self.events = deque(maxlen=capacity)
        self.next_id = 1

    @classmethod
    def from_jsonl(cls, path, capacity=256):
        engine = cls(capacity=capacity)
        with open(path, encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                event = json.loads(line)
                if not isinstance(event, dict) or "event_id" not in event or "step" not in event:
                    raise ValueError(f"invalid event record on line {line_number}")
                engine.events.append(event)
                try:
                    numeric_id = int(str(event["event_id"]).rsplit("-", 1)[1])
                    engine.next_id = max(engine.next_id, numeric_id + 1)
                except (IndexError, ValueError):
                    pass
        return engine

    @staticmethod
    def _metrics(snapshot):
        metrics = {
            "loss": {
                "value": snapshot["loss"],
                "event_type": "loss_shift",
                "layer": None,
                "tensor": "loss",
                "source": "document mean negative log likelihood",
            }
        }
        for name, stats in snapshot["group_stats"].items():
            layer = None
            if name.startswith("layer"):
                layer = int(name.split(".", 1)[0][5:])
            for metric, stat_key, event_type, source in (
                ("delta_rms", "delta", "weight_delta_spike", "post-Adam |current W - previous W| RMS"),
                ("gradient_rms", "gradient", "gradient_spike", "pre-Adam dLoss/dW RMS"),
            ):
                metrics[f"{metric}:{name}"] = {
                    "value": stats[stat_key]["rms"],
                    "event_type": event_type,
                    "layer": layer,
                    "tensor": name,
                    "source": source,
                }
            count = max(stats["parameter_count"], 1)
            metrics[f"sign_flip_fraction:{name}"] = {
                "value": stats["sign_flips"] / count,
                "event_type": "weight_sign_flips",
                "layer": layer,
                "tensor": name,
                "source": "fraction of tensor scalars whose sign changed at this update",
            }

        tokens = snapshot.get("tokens", [])
        if tokens:
            stage_count = len(tokens[-1]["stage_values"])
            for stage_index in range(stage_count):
                values = [
                    value
                    for token in tokens
                    for value in token["stage_values"][stage_index]
                ]
                if not values or not _finite_values(values):
                    continue
                rms = math.sqrt(sum(value * value for value in values) / len(values))
                sparsity = sum(abs(value) < 1e-3 for value in values) / len(values)
                layer = 0 if stage_index == 0 else min((stage_index - 1) // 5, max(stage_count - 2, 0))
                metrics[f"activation_rms:L{layer}:stage{stage_index}"] = {
                    "value": rms,
                    "event_type": "activation_shift",
                    "layer": layer,
                    "tensor": f"activation stage {stage_index}",
                    "source": "RMS over all observed token positions and channels in this stage",
                }
                metrics[f"activation_sparsity:L{layer}:stage{stage_index}"] = {
                    "value": sparsity,
                    "event_type": "activation_sparsity_shift",
                    "layer": layer,
                    "tensor": f"activation stage {stage_index}",
                    "source": "fraction of observed activations with abs(value) < 1e-3",
                }

        last = snapshot.get("last", {})
        for layer_index, layer_heads in enumerate(last.get("attention_entropies", [])):
            token_heads = [
                token.get("attention_entropies", [])[layer_index]
                for token in tokens
                if layer_index < len(token.get("attention_entropies", []))
            ]
            for head_index, entropy in enumerate(layer_heads):
                values = [head[head_index] for head in token_heads if head_index < len(head)]
                if not values or not _finite_values(values):
                    continue
                metrics[f"attention_entropy:L{layer_index}:H{head_index}"] = {
                    "value": sum(values) / len(values),
                    "event_type": "attention_distribution_shift",
                    "layer": layer_index,
                    "tensor": f"attention head {head_index}",
                    "source": "mean Shannon entropy over observed token positions; nats",
                }
        for relation, similarity in snapshot.get("layer_update_cosines", {}).items():
            layer = int(relation.split()[0][1:]) if relation.startswith("L") else None
            metrics[f"update_alignment:{relation}"] = {
                "value": similarity,
                "event_type": "update_direction_alignment",
                "layer": layer,
                "tensor": relation,
                "source": "cosine similarity of same-step Q/K/V tensor update vectors; descriptive, not causal",
            }
        return metrics

    @staticmethod
    def _scale_floor(metric, location):
        if "activation_sparsity" in metric:
            return 0.05
        if "sign_flip_fraction" in metric:
            return 0.001
        if "alignment" in metric or "attention_entropy" in metric:
            return 0.02
        if metric == "loss":
            return max(abs(location) * 0.01, 0.01)
        if "delta_rms" in metric or "gradient_rms" in metric:
            return max(abs(location) * 0.02, 1e-6)
        if "activation_rms" in metric:
            return max(abs(location) * 0.02, 1e-4)
        return max(abs(location) * 0.05, 1e-6)

    def observe(self, snapshot):
        """Analyze one real optimizer update; return only newly discovered events."""
        detected = []
        step = snapshot["step"]
        invalid_values = []
        for name, stats in snapshot.get("group_stats", {}).items():
            for statistic_name, statistic in stats.items():
                if isinstance(statistic, dict):
                    for field, value in statistic.items():
                        if isinstance(value, (int, float)) and not math.isfinite(value):
                            invalid_values.append((name, f"{statistic_name}.{field}", value))
        for tensor, field, value in invalid_values:
            event = {
                "event_id": f"EV-{self.next_id:06d}",
                "step": step,
                "kind": "non_finite_observation",
                "layer": int(tensor.split(".", 1)[0][5:]) if tensor.startswith("layer") else None,
                "tensor": tensor,
                "metric": field,
                "value": repr(value),
                "baseline_median": None,
                "baseline_mad_scale": None,
                "robust_score": None,
                "threshold": self.threshold,
                "direction": "invalid",
                "source": "non-finite statistic in actual collector snapshot",
                "classification": "observed data integrity event; not an anomaly diagnosis",
            }
            self.next_id += 1
            self.events.append(event)
            detected.append(event)
        for key, metric in self._metrics(snapshot).items():
            value = metric["value"]
            if not math.isfinite(value):
                continue
            prior = self.baselines[key]
            if len(prior) >= self.warmup:
                location, mad_scale = robust_location_scale(prior)
                floor = self._scale_floor(key, location)
                scale = max(mad_scale, floor)
                score = (value - location) / scale
                if abs(score) >= self.threshold:
                    last_step = self.last_emitted.get(key, -10**12)
                    if step - last_step > self.cooldown:
                        event = {
                            "event_id": f"EV-{self.next_id:06d}",
                            "step": step,
                            "kind": self._directional_kind(metric["event_type"], score),
                            "layer": metric["layer"],
                            "tensor": metric["tensor"],
                            "metric": key,
                            "value": value,
                            "previous_step": step - 1,
                            "baseline_median": location,
                            "baseline_mad_scale": mad_scale,
                            "baseline_samples": len(prior),
                            "robust_score": score,
                            "severity": abs(score),
                            "threshold": self.threshold,
                            "direction": "up" if score > 0 else "down",
                            "source": metric["source"],
                            "classification": "observed candidate; robust deviation from prior window, not a causal diagnosis",
                        }
                        self.next_id += 1
                        self.events.append(event)
                        detected.append(event)
                        self.last_emitted[key] = step
            prior.append(value)
        return detected

    @staticmethod
    def _directional_kind(event_type, score):
        if event_type == "gradient_spike":
            return "gradient_spike" if score > 0 else "gradient_drop"
        if event_type == "weight_delta_spike":
            return "weight_delta_spike" if score > 0 else "weight_delta_contraction"
        if event_type == "weight_sign_flips":
            return "weight_sign_flip_burst" if score > 0 else "weight_sign_flip_reduction"
        return event_type

    def recent(self, count=12):
        return list(self.events)[-count:]

    def get(self, event_id):
        return next((event for event in self.events if event["event_id"] == event_id), None)

    @property
    def count(self):
        return len(self.events)
