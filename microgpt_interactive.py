"""Train the Python model on names entered in the browser."""

import argparse
import random
from pathlib import Path

from core.microgpt_collector import StateCollector
from core.microgpt_events import EventEngine
from core.microgpt_training import BLOCK_SIZE, create_model, evaluate_document, train_model
from core.microgpt_wall import LiveDashboard


class InteractiveTrainer:
    def __init__(self, host="127.0.0.1", port=8765):
        self.model, _, self.token_chars = create_model(
            Path(__file__).with_name("input.txt"), random.Random(42)
        )
        self.bos = len(self.token_chars)
        self.collector = StateCollector(self.model.state_dict)
        self.event_engine = EventEngine()
        self.optimizer_state = None
        self.step = 0
        self.dashboard = LiveDashboard(host, port, submit_handler=self.train_name)
        self.publish()

    def publish(self):
        snapshot = self.collector.latest or {}
        self.dashboard.publish(
            self.collector.latest,
            self.collector.latest_tensors,
            self.event_engine.recent(8),
            status="ready",
            metadata={
                "interactive": True,
                "token_chars": self.token_chars,
                "input_text": snapshot.get("input_text"),
                "next_prediction": snapshot.get("next_prediction"),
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

        self.optimizer_state = train_model(
            self.model,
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
        self.event_engine.observe(snapshot)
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
        self.publish()
        return snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train microGPT on names entered in the browser."
    )
    parser.add_argument("--host", default="127.0.0.1", help="dashboard bind address")
    parser.add_argument("--port", type=int, default=8765, help="dashboard port")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("port must be between 0 and 65535")

    try:
        trainer = InteractiveTrainer(args.host, args.port)
    except OSError as error:
        parser.error(f"cannot start: {error}")
    print(f"Enter names at {trainer.dashboard.url}", flush=True)
    trainer.dashboard.wait()


if __name__ == "__main__":
    main()
