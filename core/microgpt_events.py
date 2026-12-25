"""Robust, read-only event discovery over observed microGPT update snapshots."""

from collections import defaultdict, deque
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

    def __init__(self, window=32, warmup=8, threshold=5.0, cooldown=3):
        self.warmup = warmup
        self.threshold = threshold
        self.cooldown = cooldown
        self.baselines = defaultdict(lambda: deque(maxlen=window))
        self.last_emitted = {}
        self.events = deque(maxlen=256)
        self.next_id = 1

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

        tokens = snapshot["tokens"]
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
                layer = max(stage_index - 1, 0) // 5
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

        # The entropy can reach ln(letters read), so only its share of that is comparable between names of
        # different length. The first position has a single letter to attend to and says nothing.
        later = list(enumerate(tokens))[1:]
        for layer_index, layer_heads in enumerate(tokens[-1]["attention_entropies"] if later else []):
            for head_index in range(len(layer_heads)):
                values = [
                    token["attention_entropies"][layer_index][head_index] / math.log(position + 1)
                    for position, token in later
                ]
                if not _finite_values(values):
                    continue
                metrics[f"attention_entropy:L{layer_index}:H{head_index}"] = {
                    "value": sum(values) / len(values),
                    "event_type": "attention_distribution_shift",
                    "layer": layer_index,
                    "tensor": f"attention head {head_index}",
                    "source": "attention entropy as a share of its maximum, averaged over the positions after the first",
                }
        for relation, similarity in snapshot["layer_update_cosines"].items():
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

    def observe(self, snapshot):
        """Analyze one real optimizer update; return only newly discovered events."""
        detected = []
        step = snapshot["step"]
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
        # The page names the last one, so the strongest of an update comes last.
        return sorted(self.events, key=lambda event: (event["step"], event["severity"]))[-count:]
