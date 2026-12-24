"""Shared scalar-autograd GPT model used by the instrumented variants."""

import math
import random


class Value:
    __slots__ = ("data", "grad", "_children", "_local_grads")

    def __init__(self, data, children=(), local_grads=()):
        self.data = data
        self.grad = 0
        self._children = children
        self._local_grads = local_grads

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, other):
        return Value(self.data**other, (self,), (other * self.data ** (other - 1),))

    def log(self):
        return Value(math.log(self.data), (self,), (1 / self.data,))

    def exp(self):
        return Value(math.exp(self.data), (self,), (math.exp(self.data),))

    def relu(self):
        return Value(max(0, self.data), (self,), (float(self.data > 0),))

    def __neg__(self):
        return self * -1

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * other**-1

    def __rtruediv__(self, other):
        return other * self**-1

    def backward(self):
        topo = []
        visited = set()

        def build_topo(value):
            if value not in visited:
                visited.add(value)
                for child in value._children:
                    build_topo(child)
                topo.append(value)

        build_topo(self)
        self.grad = 1
        for value in reversed(topo):
            for child, local_grad in zip(value._children, value._local_grads):
                child.grad += local_grad * value.grad


def linear(x, weights):
    return [sum(weight * value for weight, value in zip(row, x)) for row in weights]


def softmax(logits):
    max_value = max(value.data for value in logits)
    exponentials = [(value - max_value).exp() for value in logits]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def rmsnorm(values):
    mean_square = sum(value * value for value in values) / len(values)
    scale = (mean_square + 1e-5) ** -0.5
    return [value * scale for value in values]


def initialize_parameters(vocab_size, rng=random, n_embd=16, n_layer=1, block_size=16):
    def matrix(rows, columns, std=0.08):
        return [
            [Value(rng.gauss(0, std)) for _ in range(columns)]
            for _ in range(rows)
        ]

    state_dict = {
        "wte": matrix(vocab_size, n_embd),
        "wpe": matrix(block_size, n_embd),
        "lm_head": matrix(vocab_size, n_embd),
    }
    for layer in range(n_layer):
        state_dict[f"layer{layer}.attn_wq"] = matrix(n_embd, n_embd)
        state_dict[f"layer{layer}.attn_wk"] = matrix(n_embd, n_embd)
        state_dict[f"layer{layer}.attn_wv"] = matrix(n_embd, n_embd)
        state_dict[f"layer{layer}.attn_wo"] = matrix(n_embd, n_embd)
        state_dict[f"layer{layer}.mlp_fc1"] = matrix(4 * n_embd, n_embd)
        state_dict[f"layer{layer}.mlp_fc2"] = matrix(n_embd, 4 * n_embd)
    params = [
        parameter
        for matrix_values in state_dict.values()
        for row in matrix_values
        for parameter in row
    ]
    return state_dict, params


class MicroGPTModel:
    def __init__(self, state_dict, n_head=4):
        self.state_dict = state_dict
        self.n_layer = sum(key.endswith(".attn_wq") for key in state_dict)
        self.n_head = n_head
        self.n_embd = len(state_dict["wte"][0])
        if self.n_embd % self.n_head:
            raise ValueError("embedding size must be divisible by the number of heads")
        self.head_dim = self.n_embd // self.n_head

    @property
    def params(self):
        return [
            parameter
            for matrix_values in self.state_dict.values()
            for row in matrix_values
            for parameter in row
        ]

    def gpt(self, token_id, pos_id, keys, values, observer=None, capture_detail="full"):
        if capture_detail not in ("compact", "full"):
            raise ValueError("capture_detail must be 'compact' or 'full'")

        state_dict = self.state_dict
        x = [
            token_value + position_value
            for token_value, position_value in zip(
                state_dict["wte"][token_id], state_dict["wpe"][pos_id]
            )
        ]
        x = rmsnorm(x)
        activation_stages = [x] if observer is not None else None
        qkv_stages = [] if observer is not None else None
        attention_logits_by_layer = [] if observer is not None else None
        attention_probabilities_by_layer = [] if observer is not None else None

        for layer in range(self.n_layer):
            residual = x
            x = rmsnorm(x)
            if observer is not None and capture_detail == "full":
                activation_stages.append(x)
            query = linear(x, state_dict[f"layer{layer}.attn_wq"])
            key = linear(x, state_dict[f"layer{layer}.attn_wk"])
            value = linear(x, state_dict[f"layer{layer}.attn_wv"])
            if observer is not None:
                qkv_stages.append({"q": query, "k": key, "v": value})
            keys[layer].append(key)
            values[layer].append(value)

            attention_output = []
            layer_logits = []
            layer_probabilities = []
            for head in range(self.n_head):
                start = head * self.head_dim
                query_head = query[start : start + self.head_dim]
                key_history = [item[start : start + self.head_dim] for item in keys[layer]]
                value_history = [item[start : start + self.head_dim] for item in values[layer]]
                logits = [
                    sum(query_head[index] * key_history[position][index] for index in range(self.head_dim))
                    / self.head_dim**0.5
                    for position in range(len(key_history))
                ]
                probabilities = softmax(logits)
                if observer is not None:
                    layer_logits.append(logits)
                    layer_probabilities.append(probabilities)
                attention_output.extend(
                    sum(
                        probabilities[position] * value_history[position][index]
                        for position in range(len(value_history))
                    )
                    for index in range(self.head_dim)
                )
            if observer is not None:
                attention_logits_by_layer.append(layer_logits)
                attention_probabilities_by_layer.append(layer_probabilities)

            x = linear(attention_output, state_dict[f"layer{layer}.attn_wo"])
            x = [attended + previous for attended, previous in zip(x, residual)]
            if observer is not None and capture_detail == "full":
                activation_stages.append(x)
            residual = x
            x = rmsnorm(x)
            if observer is not None and capture_detail == "full":
                activation_stages.append(x)
            x = linear(x, state_dict[f"layer{layer}.mlp_fc1"])
            x = [value.relu() for value in x]
            if observer is not None and capture_detail == "full":
                activation_stages.append(x)
            x = linear(x, state_dict[f"layer{layer}.mlp_fc2"])
            x = [updated + previous for updated, previous in zip(x, residual)]
            if observer is not None:
                activation_stages.append(x)

        logits = linear(x, state_dict["lm_head"])
        if observer is not None:
            observer.capture_forward(
                token_id,
                pos_id,
                activation_stages,
                qkv_stages,
                logits,
                attention_logits_by_layer,
                attention_probabilities_by_layer,
            )
        return logits
