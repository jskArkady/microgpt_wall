"""Shared data loading, optimization, and inference routines."""

import math
import random
from pathlib import Path
from urllib.request import urlretrieve

from core.microgpt_model import softmax


N_EMBD = 16
N_HEAD = 4
N_LAYER = 1
BLOCK_SIZE = 16
LEARNING_RATE = 0.01
BETA1 = 0.85
BETA2 = 0.99
EPS_ADAM = 1e-8
NAMES_URL = "https://raw.githubusercontent.com/karpathy/makemore/refs/heads/master/names.txt"


def load_documents(input_path):
    path = Path(input_path)
    if not path.exists():
        urlretrieve(NAMES_URL, path)
    with path.open(encoding="utf-8") as source:
        return [line.strip() for line in source.read().strip().splitlines() if line.strip()]


def tokenize_document(document, token_chars, bos):
    tokens = [bos]
    tokens.extend(token_chars.index(character) for character in document)
    tokens.append(bos)
    return tokens


def train_model(
    model,
    params,
    docs,
    token_chars,
    bos,
    steps,
    observer=None,
    renderer=None,
    capture_detail="full",
    on_update=None,
    optimizer_state=None,
    optimizer_step=0,
    decay_steps=None,
):
    if steps < 1:
        raise ValueError("steps must be positive")
    if not docs:
        raise ValueError("training documents must not be empty")

    if optimizer_step < 0:
        raise ValueError("optimizer_step must be nonnegative")
    if optimizer_state is None:
        first_moment = [0.0] * len(params)
        second_moment = [0.0] * len(params)
    else:
        first_moment, second_moment = optimizer_state
        if len(first_moment) != len(params) or len(second_moment) != len(params):
            raise ValueError("optimizer state must match the model parameter count")
    decay_steps = steps if decay_steps is None else decay_steps
    if decay_steps < 0:
        raise ValueError("decay_steps must be nonnegative")

    for step in range(steps):
        global_step = optimizer_step + step
        tokens = tokenize_document(docs[step % len(docs)], token_chars, bos)
        token_count = min(BLOCK_SIZE, len(tokens) - 1)
        keys = [[] for _ in range(model.n_layer)]
        values = [[] for _ in range(model.n_layer)]
        losses = []

        for position in range(token_count):
            token_id, target_id = tokens[position], tokens[position + 1]
            logits = model.gpt(
                token_id,
                position,
                keys,
                values,
                observer=observer,
                capture_detail=capture_detail,
            )
            probabilities = softmax(logits)
            if observer is not None:
                observer.capture_prediction(target_id, probabilities)
            losses.append(-probabilities[target_id].log())

        loss = (1 / token_count) * sum(losses)
        loss.backward()
        learning_rate = (
            LEARNING_RATE * (1 - global_step / decay_steps)
            if decay_steps
            else LEARNING_RATE
        )
        if observer is not None:
            observer.capture_backward(loss, learning_rate)

        for index, parameter in enumerate(params):
            first_moment[index] = BETA1 * first_moment[index] + (1 - BETA1) * parameter.grad
            second_moment[index] = BETA2 * second_moment[index] + (1 - BETA2) * parameter.grad**2
            moment_hat = first_moment[index] / (1 - BETA1 ** (global_step + 1))
            variance_hat = second_moment[index] / (1 - BETA2 ** (global_step + 1))
            parameter.data -= learning_rate * moment_hat / (variance_hat**0.5 + EPS_ADAM)
            parameter.grad = 0

        snapshot = None
        if observer is not None:
            snapshot = observer.finish_update(global_step + 1, first_moment, second_moment)
        if renderer is not None:
            renderer.update(snapshot)
        if on_update is not None:
            on_update(global_step + 1, loss, snapshot, observer)

    if renderer is not None:
        renderer.finish()
    return first_moment, second_moment


def next_token_distribution(model, document, token_chars, bos):
    tokens = [bos, *(token_chars.index(character) for character in document)]
    tokens = tokens[:BLOCK_SIZE]
    keys = [[] for _ in range(model.n_layer)]
    values = [[] for _ in range(model.n_layer)]
    probabilities = None
    for position, token_id in enumerate(tokens):
        logits = model.gpt(token_id, position, keys, values)
        probabilities = softmax(logits)
    if probabilities is None:
        raise ValueError("at least the beginning-of-sequence token is required")
    return [probability.data for probability in probabilities]


def evaluate_document(model, document, token_chars, bos):
    """Return the mean loss on a document and the distribution after its last character, without training."""
    tokens = tokenize_document(document, token_chars, bos)
    token_count = min(BLOCK_SIZE, len(tokens) - 1)
    keys = [[] for _ in range(model.n_layer)]
    values = [[] for _ in range(model.n_layer)]
    loss = 0.0
    for position in range(token_count):
        logits = model.gpt(tokens[position], position, keys, values)
        probabilities = [probability.data for probability in softmax(logits)]
        loss -= math.log(probabilities[tokens[position + 1]]) / token_count
    return loss, probabilities


def generate_samples(model, rng=random, sample_count=20, temperature=0.5, block_size=BLOCK_SIZE):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if sample_count < 0:
        raise ValueError("sample_count must be nonnegative")

    bos = len(model.state_dict["wte"]) - 1
    vocab_size = len(model.state_dict["wte"])
    samples = []
    for _ in range(sample_count):
        keys = [[] for _ in range(model.n_layer)]
        values = [[] for _ in range(model.n_layer)]
        token_id = bos
        sample = []
        for position in range(block_size):
            logits = model.gpt(token_id, position, keys, values)
            probabilities = softmax([logit / temperature for logit in logits])
            token_id = rng.choices(range(vocab_size), weights=[probability.data for probability in probabilities])[0]
            if token_id == bos:
                break
            sample.append(token_id)
        samples.append(sample)
    return samples
