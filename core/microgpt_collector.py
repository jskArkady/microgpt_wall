"""Record what one training update computes and changes, in the form microgpt_wall.html reads."""

import math


def rms(values):
    return math.sqrt(sum(value * value for value in values) / len(values)) if values else 0.0


def cosine_similarity(left, right):
    denominator = math.sqrt(sum(value * value for value in left) * sum(value * value for value in right))
    if denominator == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / denominator


def entropy(probabilities):
    return -sum(value * math.log(max(value, 1e-12)) for value in probabilities)


def flatten(matrix):
    return [value for row in matrix for value in row]


class StateCollector:
    """Observe a training run. It only reads the model."""

    def __init__(self, state_dict):
        self.state_dict = state_dict
        self.weights = self._matrices("data")
        self.forward_events = []
        self.pending = None
        self.latest = None
        # Every weight before and after the latest update, with its gradient. Kept beside the snapshot, not in it.
        self.latest_tensors = None

    def _matrices(self, field):
        return {
            name: [[getattr(parameter, field) for parameter in row] for row in matrix]
            for name, matrix in self.state_dict.items()
        }

    def capture_forward(self, token_id, position, activation_stages, qkv_stages, logits, attention_probabilities):
        if position == 0:
            self.forward_events = []
        self.forward_events.append({
            "token_id": token_id,
            "position": position,
            "activation_stages": activation_stages,
            "qkv_stages": qkv_stages,
            "logits": logits,
            "attention_probabilities": attention_probabilities,
        })

    def capture_prediction(self, target_id, probabilities):
        self.forward_events[-1]["target_id"] = target_id
        self.forward_events[-1]["prediction"] = probabilities

    @staticmethod
    def _token_record(event):
        probabilities = [node.data for node in event["prediction"]]
        attention = [
            [[node.data for node in head] for head in layer]
            for layer in event["attention_probabilities"]
        ]
        predicted_id = max(range(len(probabilities)), key=probabilities.__getitem__)
        return {
            "position": event["position"],
            "token_id": event["token_id"],
            "target_id": event["target_id"],
            "predicted_id": predicted_id,
            "confidence": probabilities[predicted_id],
            "target_probability": probabilities[event["target_id"]],
            "stage_values": [[node.data for node in stage] for stage in event["activation_stages"]],
            "stage_gradients": [[node.grad for node in stage] for stage in event["activation_stages"]],
            "qkv_values": [
                {key: [node.data for node in vector] for key, vector in layer.items()}
                for layer in event["qkv_stages"]
            ],
            "attention_probabilities": attention,
            "attention_entropies": [[entropy(head) for head in layer] for layer in attention],
            "logits": [node.data for node in event["logits"]],
            "probabilities": probabilities,
        }

    def capture_backward(self, loss, learning_rate):
        self.pending = {
            "loss": loss.data,
            "learning_rate": learning_rate,
            "tokens": [self._token_record(event) for event in self.forward_events],
            "gradients": self._matrices("grad"),
        }
        self.forward_events = []

    def finish_update(self, step):
        before, after, gradients = self.weights, self._matrices("data"), self.pending["gradients"]
        changes = {
            name: [value - old for value, old in zip(flatten(matrix), flatten(before[name]))]
            for name, matrix in after.items()
        }
        group_stats = {
            name: {
                "gradient": {"rms": rms(flatten(gradients[name]))},
                "delta": {"rms": rms(changes[name])},
                "sign_flips": sum(
                    old * new < 0 for old, new in zip(flatten(before[name]), flatten(matrix))
                ),
                "parameter_count": len(changes[name]),
            }
            for name, matrix in after.items()
        }
        layer_update_cosines = {}
        for layer in range(sum(name.endswith(".attn_wq") for name in changes)):
            for left, right in ("qk", "qv", "kv"):
                layer_update_cosines[f"L{layer} {left.upper()}:{right.upper()}"] = cosine_similarity(
                    changes[f"layer{layer}.attn_w{left}"], changes[f"layer{layer}.attn_w{right}"]
                )
        snapshot = {
            "step": step,
            "loss": self.pending["loss"],
            "learning_rate": self.pending["learning_rate"],
            "tokens": self.pending["tokens"],
            "last": self.pending["tokens"][-1],
            "group_stats": group_stats,
            "layer_update_cosines": layer_update_cosines,
        }
        self.latest_tensors = {"before": before, "after": after, "gradient": gradients}
        self.weights = after
        self.latest = snapshot
        self.pending = None
        return snapshot
