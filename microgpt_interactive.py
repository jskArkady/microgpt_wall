"""Train the character GPT from names submitted in the browser dashboard."""

import argparse
import random
from pathlib import Path

from core.microgpt_model import MicroGPTModel, initialize_parameters
from core.microgpt_observatory_events import EventEngine
from core.microgpt_reality_viz import StateCollector
from core.microgpt_training import (
    BLOCK_SIZE,
    N_EMBD,
    N_HEAD,
    N_LAYER,
    evaluate_document,
    load_documents,
    train_model,
)
from core.microgpt_wall import LiveDashboard


class InteractiveTrainer:
    def __init__(self, host="127.0.0.1", port=8765):
        rng = random.Random(42)
        documents = load_documents(Path(__file__).with_name("input.txt"))
        rng.shuffle(documents)
        self.token_chars = sorted(set("".join(documents)))
        self.bos = len(self.token_chars)
        state_dict, self.params = initialize_parameters(
            self.bos + 1,
            rng=rng,
            n_embd=N_EMBD,
            n_layer=N_LAYER,
            block_size=BLOCK_SIZE,
        )
        self.model = MicroGPTModel(state_dict, n_head=N_HEAD)
        self.collector = StateCollector(state_dict, self.params, history_size=96)
        self.event_engine = EventEngine()
        self.optimizer_state = None
        self.step = 0
        self.dashboard = LiveDashboard(host, port, submit_handler=self.train_name)
        self.dashboard.publish(
            None,
            self.collector.history,
            self.event_engine.recent(8),
            status="ready",
            metadata={
                "interactive": True,
                "token_chars": self.token_chars,
                "max_name_length": BLOCK_SIZE - 1,
            },
        )

    def train_name(self, raw_name):
        name = raw_name.strip().lower()
        if not name:
            raise ValueError("enter a non-empty name")
        if len(name) > BLOCK_SIZE - 1:
            raise ValueError(f"name must be at most {BLOCK_SIZE - 1} characters")
        unsupported = sorted(set(name) - set(self.token_chars))
        if unsupported:
            raise ValueError(
                f"unsupported characters: {', '.join(repr(character) for character in unsupported)}"
            )

        metadata = {
            "interactive": True,
            "token_chars": self.token_chars,
            "input_text": name,
            "max_name_length": BLOCK_SIZE - 1,
        }
        self.dashboard.publish(
            self.collector.latest,
            self.collector.history,
            self.event_engine.recent(8),
            status="training",
            metadata={**metadata, "input_text": (self.collector.latest or {}).get("input_text")},
            tensors=self.collector.latest_tensors,
        )
        self.optimizer_state = train_model(
            self.model,
            self.params,
            [name],
            self.token_chars,
            self.bos,
            1,
            observer=self.collector,
            optimizer_state=self.optimizer_state,
            optimizer_step=self.step,
            decay_steps=0,
        )
        self.step += 1
        snapshot = self.collector.latest
        events = self.event_engine.observe(snapshot)
        loss_after, probabilities = evaluate_document(
            self.model, name, self.token_chars, self.bos
        )
        top_ids = sorted(
            range(len(probabilities)),
            key=probabilities.__getitem__,
            reverse=True,
        )[:5]
        top = [
            {
                "token": self.token_chars[token_id] if token_id != self.bos else "BOS",
                "probability": probabilities[token_id],
            }
            for token_id in top_ids
        ]
        snapshot["input_text"] = name
        snapshot["loss_after"] = loss_after
        snapshot["next_probabilities"] = probabilities
        snapshot["next_prediction"] = {
            "token": top[0]["token"],
            "probability": top[0]["probability"],
            "top": top,
        }
        self.dashboard.publish(
            snapshot,
            self.collector.history,
            self.event_engine.recent(8),
            status="ready",
            metadata={
                **metadata,
                "events_this_update": events,
                "next_prediction": snapshot["next_prediction"],
            },
            tensors=self.collector.latest_tensors,
        )
        return snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train microGPT on names entered in the live browser dashboard."
    )
    parser.add_argument("--host", default="127.0.0.1", help="dashboard bind address")
    parser.add_argument("--port", type=int, default=8765, help="dashboard port")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("port must be between 0 and 65535")

    trainer = InteractiveTrainer(args.host, args.port)
    print(f"Interactive microGPT dashboard: {trainer.dashboard.url}")
    print(f"Vocabulary: {''.join(trainer.token_chars)} · max name length: {BLOCK_SIZE - 1}")
    trainer.dashboard.wait()


if __name__ == "__main__":
    main()
