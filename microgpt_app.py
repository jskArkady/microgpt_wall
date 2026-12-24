"""CLI composition for the instrumented microGPT variants."""

import argparse
import random
import sys
from pathlib import Path

from core.microgpt_model import MicroGPTModel, initialize_parameters, softmax
from core.microgpt_training import (
    BLOCK_SIZE,
    N_EMBD,
    N_HEAD,
    N_LAYER,
    generate_samples,
    load_documents,
    train_model,
)


def _components(variant):
    if variant == "live":
        from core.microgpt_viz import AsciiRenderer, StateCollector

        return StateCollector, AsciiRenderer, False
    if variant == "evolved":
        from core.microgpt_reality_viz import AsciiRenderer, StateCollector

        return StateCollector, AsciiRenderer, False
    if variant == "space":
        from core.microgpt_reality_viz import LivingSpaceRenderer, StateCollector

        return StateCollector, LivingSpaceRenderer, False
    if variant in ("observatory", "reality"):
        from core.microgpt_observatory_events import EventEngine
        from core.microgpt_reality_viz import NeuralObservatoryRenderer, StateCollector

        return StateCollector, NeuralObservatoryRenderer, EventEngine
    raise ValueError(f"unknown microGPT variant: {variant}")


def _parser(variant, renderer_type):
    descriptions = {
        "live": "Train microGPT with live ASCII state visualization.",
        "evolved": "Train microGPT with live ASCII state visualization.",
        "space": "Train microGPT inside a data-driven ASCII neural space.",
        "observatory": "Observe and explore actual microGPT state in a live ASCII observatory.",
        "reality": "Observe and explore actual microGPT state in a live ASCII observatory.",
    }
    parser = argparse.ArgumentParser(description=descriptions[variant])
    parser.add_argument("--steps", type=int, default=1000, help="number of training updates")
    parser.add_argument("--mode", choices=renderer_type.MODES, default="hybrid" if variant in ("live", "evolved") else "universe")

    if variant in ("live", "evolved"):
        parser.add_argument("--layer", type=int, default=0, help="layer to inspect")
        parser.add_argument("--refresh-every", type=int, default=1, help="render every N updates")
        parser.add_argument("--speed", type=float, default=1.0, help="render delay multiplier")
        parser.add_argument("--threshold", type=float, default=0.25, help="relative delta highlight threshold")
        parser.add_argument("--blink-strength", type=float, default=0.5, help="delta emphasis from 0 to 1")
        parser.add_argument("--history", type=int, default=160 if variant == "live" else 96, help="number of real update snapshots retained")
        if variant == "evolved":
            _add_surface_options(parser)
        parser.add_argument("--no-blink", action="store_true", help="disable delta emphasis")
        parser.add_argument("--no-color", action="store_true", help="disable ANSI colors")
        if variant == "evolved":
            parser.add_argument("--reduced-motion", action="store_true", help="disable replay and render delays")
        return parser

    parser.add_argument("--view", choices=("space", "panels"), default="space", help="3D ASCII space or preserved 2D panels")
    parser.add_argument("--projection", choices=("perspective", "orthographic"), default="perspective")
    parser.add_argument("--yaw", type=float, default=0.35, help="initial camera yaw in radians")
    parser.add_argument("--pitch", type=float, default=0.42, help="initial camera pitch in radians")
    parser.add_argument("--zoom", type=float, default=1.0, help="initial camera zoom")
    parser.add_argument("--layer", type=int, default=0, help="layer to inspect")
    parser.add_argument("--refresh-every", type=int, default=1, help="render every N updates")
    parser.add_argument("--speed", type=float, default=1.0, help="render delay multiplier")
    parser.add_argument("--threshold", type=float, default=0.25, help="relative delta highlight threshold")
    parser.add_argument("--blink-strength", type=float, default=0.5, help="delta emphasis from 0 to 1")
    parser.add_argument("--history", type=int, default=96, help="number of real update snapshots retained")
    _add_surface_options(parser)
    parser.add_argument("--reduced-motion", action="store_true", help="disable replay and render delays")
    if variant in ("observatory", "reality"):
        _add_event_options(parser)
        parser.add_argument("--replay-events", help="read-only JSONL event timeline; does not load or modify model weights")
        parser.add_argument("--no-inspector", action="store_true", help="hide the event/source inspector by default")
    if variant == "reality":
        parser.add_argument("--compare-input", action="append", help="input document for a same-checkpoint, read-only comparison; provide exactly two")
        parser.add_argument("--dashboard", action="store_true", help="serve the five-generation live wall")
        parser.add_argument("--dashboard-host", default="127.0.0.1", help="dashboard bind address")
        parser.add_argument("--dashboard-port", type=int, default=8765, help="dashboard HTTP port")
    return parser


def _add_surface_options(parser):
    parser.add_argument("--surface-size", type=int, choices=(4, 8, 16), default=8, help="block-mean tensor projection resolution")
    parser.add_argument("--smoothing", type=float, default=0.3, help="EMA alpha for view-only surface texture")
    parser.add_argument("--scale-mode", choices=("fixed", "adaptive"), default="adaptive")
    parser.add_argument("--charset", choices=("ascii", "unicode"), default="ascii")


def _add_event_options(parser):
    parser.add_argument("--event-window", type=int, default=32, help="prior updates used for robust event baseline")
    parser.add_argument("--event-warmup", type=int, default=8, help="prior observations required before detection")
    parser.add_argument("--event-z", type=float, default=5.0, help="absolute robust-z event threshold")
    parser.add_argument("--event-cooldown", type=int, default=3, help="minimum updates between same-metric events")
    parser.add_argument("--event-capacity", type=int, default=256, help="bounded recent event records kept in memory")


def _validate_args(parser, args, variant):
    if args.steps < 1:
        parser.error("steps must be positive")
    if hasattr(args, "refresh_every") and (args.refresh_every < 1 or args.history < 1):
        parser.error("refresh interval and history size must be positive")
    if hasattr(args, "speed") and (
        args.speed <= 0
        or not 0 <= args.threshold <= 1
        or not 0 <= args.blink_strength <= 1
    ):
        parser.error("speed must be positive and threshold/blink strength must be in [0, 1]")
    if hasattr(args, "smoothing") and not 0 < args.smoothing <= 1:
        parser.error("smoothing must be in (0, 1]")
    if hasattr(args, "zoom") and not 0.4 <= args.zoom <= 2.5:
        parser.error("zoom must be in [0.4, 2.5]")
    if hasattr(args, "event_window"):
        if args.event_window < 3 or args.event_warmup < 3 or args.event_warmup > args.event_window:
            parser.error("event window must be >= warmup >= 3")
        if args.event_z <= 0 or args.event_cooldown < 0 or args.event_capacity < 1:
            parser.error("event-z/capacity must be positive and cooldown nonnegative")
    if variant == "reality" and args.compare_input and len(args.compare_input) != 2:
        parser.error("--compare-input must be provided exactly twice")
    if hasattr(args, "layer") and not 0 <= args.layer < N_LAYER:
        parser.error(f"--layer must be in [0, {N_LAYER - 1}]")


def _print_samples(model, token_chars, variant):
    if variant == "visualized":
        print("\n--- inference (new, hallucinated names) ---")
    else:
        print("\n--- inference (weights fixed; live visualization is training-only) ---")
    original_weights = [parameter.data for parameter in model.params]
    samples = generate_samples(model, rng=random)
    for sample_index, token_ids in enumerate(samples):
        text = "".join(token_chars[token_id] for token_id in token_ids)
        print(f"sample {sample_index + 1:2d}: {text}")
    if variant in ("evolved", "space", "observatory", "reality"):
        if any(parameter.data != original for parameter, original in zip(model.params, original_weights)):
            raise RuntimeError("inference unexpectedly changed model weights")
        print("inference weight check: unchanged")


def run_variant(variant, argv=None):
    state_collector, renderer_type, event_engine_type = _components(variant)
    parser = _parser(variant, renderer_type)
    args = parser.parse_args(argv)
    _validate_args(parser, args, variant)

    event_engine = None
    if event_engine_type:
        if getattr(args, "replay_events", None):
            event_engine = event_engine_type.from_jsonl(args.replay_events, capacity=args.event_capacity)
            print("RECORDED OBSERVATION EVENTS (event payload only; no model snapshot reconstructed)")
            if not event_engine.events:
                print("No event records in file.")
            for event in event_engine.events:
                print(
                    f"{event['event_id']} step={event['step']} {event['kind']} "
                    f"layer={event.get('layer')} tensor={event['tensor']} metric={event['metric']} "
                    f"value={event['value']} z={event.get('robust_score')} source={event['source']}"
                )
            return
        event_engine = event_engine_type(
            window=args.event_window,
            warmup=args.event_warmup,
            threshold=args.event_z,
            cooldown=args.event_cooldown,
            capacity=args.event_capacity,
        )

    random.seed(42)
    docs = load_documents(Path(__file__).with_name("input.txt"))
    random.shuffle(docs)
    print(f"num docs: {len(docs)}")
    token_chars = sorted(set("".join(docs)))
    bos = len(token_chars)
    vocab_size = len(token_chars) + 1
    print(f"vocab size: {vocab_size}")

    state_dict, params = initialize_parameters(
        vocab_size,
        rng=random,
        n_embd=N_EMBD,
        n_layer=N_LAYER,
        block_size=BLOCK_SIZE,
    )
    model = MicroGPTModel(state_dict, n_head=N_HEAD)
    print(f"num params: {len(params)}")
    collector = state_collector(
        state_dict,
        params,
        layer=getattr(args, "layer", 0),
        history_size=args.history,
        **(
            {"surface_size": args.surface_size, "smoothing": args.smoothing}
            if hasattr(args, "surface_size")
            else {}
        ),
    )
    renderer_options = {
        "mode": args.mode,
        "refresh_every": getattr(args, "refresh_every", 1),
        "speed": getattr(args, "speed", 1.0),
        "threshold": getattr(args, "threshold", 0.25),
        "blink_strength": getattr(args, "blink_strength", 0.5),
        "blink": not getattr(args, "no_blink", False),
        "color": not getattr(args, "no_color", False),
    }
    if variant in ("evolved", "space", "observatory", "reality"):
        renderer_options.update(
            smoothing=args.smoothing,
            scale_mode=args.scale_mode,
            charset=args.charset,
            reduced_motion=args.reduced_motion,
        )
    if variant in ("space", "observatory", "reality"):
        renderer_options.update(
            view=args.view,
            projection=args.projection,
            yaw=args.yaw,
            pitch=args.pitch,
            zoom=args.zoom,
        )
    if variant in ("observatory", "reality"):
        renderer_options.update(
            event_engine=event_engine,
            inspect=not args.no_inspector,
        )
    renderer = renderer_type(collector, token_chars, args.steps, **renderer_options)

    dashboard = None
    if variant == "reality" and args.dashboard:
        from core.microgpt_wall import LiveDashboard

        dashboard = LiveDashboard(args.dashboard_host, args.dashboard_port)
        print(f"4K visualization wall: {dashboard.url}")

    def publish(snapshot, current_collector, status="training"):
        if dashboard:
            dashboard.publish(
                snapshot,
                current_collector.history,
                renderer.event_engine.recent(8),
                status=status,
                metadata={
                    "token_chars": token_chars,
                    "input_text": docs[(snapshot["step"] - 1) % len(docs)],
                },
                tensors=current_collector.latest_tensors,
            )

    train_model(
        model,
        params,
        docs,
        token_chars,
        bos,
        args.steps,
        observer=collector,
        renderer=renderer,
        capture_detail="compact" if variant == "live" else "full",
        on_update=lambda _step, _loss, snapshot, current_collector: publish(
            snapshot, current_collector
        ),
    )

    if variant == "reality" and args.compare_input:
        from core.microgpt_reality_experiments import compare_model_inputs, render_input_comparison

        report, trace_a, trace_b = compare_model_inputs(
            args.compare_input[0],
            args.compare_input[1],
            params,
            token_chars,
            bos,
            BLOCK_SIZE,
            N_LAYER,
            model.gpt,
            softmax,
        )
        print("\n--- controlled read-only input experiment (same final weights) ---")
        print(render_input_comparison(report, trace_a, trace_b))

    _print_samples(model, token_chars, variant)
    if dashboard:
        publish(collector.latest, collector, status="complete")
        print("Dashboard stays available until its Stop dashboard button is used or Ctrl+C is pressed.")
        dashboard.wait()


VARIANTS = ("live", "evolved", "space", "observatory", "reality")


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] in VARIANTS:
        run_variant(arguments[0], arguments[1:])
        return

    parser = argparse.ArgumentParser(
        description="Run a microGPT visualization variant."
    )
    parser.add_argument("variant", choices=VARIANTS)
    if not arguments:
        parser.print_help()
        return
    parser.parse_args(arguments)


if __name__ == "__main__":
    main()
