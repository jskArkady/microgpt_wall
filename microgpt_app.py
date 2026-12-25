"""Train the Python model on input.txt and follow the run in the browser."""

import argparse
import random
from pathlib import Path

from core.microgpt_collector import StateCollector
from core.microgpt_events import EventEngine
from core.microgpt_training import create_model, generate_samples, train_model
from core.microgpt_wall import LiveDashboard


class Stopped(Exception):
    """The page's Stop button was pressed before the command was done."""


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train microGPT on input.txt and follow the run in the browser."
    )
    parser.add_argument("--steps", type=int, default=1000, help="number of training updates")
    parser.add_argument("--host", default="127.0.0.1", help="dashboard bind address")
    parser.add_argument("--port", type=int, default=8765, help="dashboard port")
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("steps must be positive")
    if not 0 <= args.port <= 65535:
        parser.error("port must be between 0 and 65535")

    rng = random.Random(42)
    model, docs, token_chars = create_model(Path(__file__).with_name("input.txt"), rng)
    collector = StateCollector(model.state_dict)
    events = EventEngine()
    try:
        dashboard = LiveDashboard(args.host, args.port)
    except OSError as error:
        parser.error(f"cannot start: {error}")

    def publish(status):
        step = collector.latest["step"]
        dashboard.publish(
            collector.latest,
            collector.latest_tensors,
            events.recent(8),
            status=status,
            metadata={"token_chars": token_chars, "input_text": docs[(step - 1) % len(docs)]},
        )

    def on_update(step, loss, snapshot, observer):
        events.observe(snapshot)
        publish("training")
        check_stop()

    def check_stop():
        if dashboard.stop_event.is_set():
            raise Stopped

    try:
        print(f"Training {args.steps} updates. Follow them at {dashboard.url}", flush=True)
        train_model(
            model, docs, token_chars, len(token_chars), args.steps, observer=collector, on_update=on_update
        )
        publish("complete")
        print("\nNames made up by the trained model:")
        for sample in generate_samples(model, rng):
            check_stop()
            print("  " + "".join(token_chars[token_id] for token_id in sample), flush=True)
        print("\nThe page stays available until its Stop button or Ctrl+C is pressed.", flush=True)
        dashboard.wait()
    except (KeyboardInterrupt, Stopped):
        done = collector.latest["step"] if collector.latest else 0
        print(f"\nStopped after {done} of {args.steps} updates.")
    finally:
        dashboard.close()


if __name__ == "__main__":
    main()
