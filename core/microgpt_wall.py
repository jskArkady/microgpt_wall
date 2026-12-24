"""Serve the live five-generation microGPT visualization wall."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import threading
from urllib.parse import parse_qs, urlsplit


# Added only to the page this server sends. microgpt_wall.html itself stays free of
# network calls so it keeps working as a standalone local file.
LIVE_BRIDGE = """
<script>
    (() => {
        const element = id => document.getElementById(id);
        let run = null, shown = "", shownStep = null, waited = false, stopped = false, sending = false, curve = [];
        document.querySelector(".file-button").hidden = true;
        document.querySelector(".subtitle").textContent = "live view of the Python model";
        const stop = document.createElement("button");
        stop.type = "button";
        stop.className = "stop";
        stop.textContent = "Stop dashboard";
        stop.addEventListener("click", async () => {
            await fetch("/api/stop", { method: "POST" });
            setStatus("DASHBOARD STOPPED · LAST STATE SHOWN");
            stopped = true;
        });
        document.querySelector(".readout").append(stop);

        // Repaints only when the text really changes, so a waiting page stays idle. Nothing replaces the stop
        // message, not even a request that was already on its way.
        function setStatus(text) {
            if (stopped || statusOverride === text) return;
            statusOverride = text;
            schedulePaint();
        }

        // Every update's loss, fetched piece by piece: polling can miss updates, the server's list does not.
        async function readCurve() {
            const response = await fetch(`/api/curve?from=${curve.length}`, { cache: "no-store" });
            const { run: owner, total, entries } = await response.json();
            if (owner !== run) return false;
            if (total >= curve.length) curve = curve.concat(entries);
            return true;
        }

        async function refresh() {
            try {
                const response = await fetch("/api/latest", { cache: "no-store" });
                const data = await response.json(), step = data.snapshot?.step ?? null;
                if (data.run !== run) {
                    // A restarted server is a different model, even when its step numbers match.
                    run = data.run;
                    shown = "";
                    shownStep = null;
                    curve = [];
                }
                const version = `${data.status}:${step ?? "none"}`, fresh = step !== null && step !== shownStep;
                if (version !== shown && (!fresh || await readCurve()) && !stopped) {
                    // Decided after the last await. While someone replays or steps back, a running training
                    // must not swap the picture under them.
                    if (fresh && !data.interactive && shownStep !== null && inspecting()) {
                        setStatus(`PYTHON MODEL · NOW AT UPDATE ${step}, SHOWING ${shownStep}`);
                    } else {
                        setTrainingControls(Boolean(data.interactive));
                        element("train-many").hidden = true;
                        if (fresh) {
                            const replay = Boolean(data.interactive) && (waited || shownStep !== null);
                            const history = curve.filter(entry => entry.step <= step);
                            showPayload({ ...normalizePayload({ ...data, history }), status: data.status }, { replay });
                            shownStep = step;
                        }
                        waited ||= step === null;
                        const sample = payload.provenance?.source === "synthetic-demo";
                        setStatus(step !== null ? `PYTHON MODEL · ${data.status}`.toUpperCase()
                            : `${sample ? "SAMPLE DATA" : "LAST STATE SHOWN"} · WAITING FOR THE PYTHON MODEL`);
                        shown = version;
                    }
                }
            } catch (error) {
                setStatus("PYTHON SERVER UNAVAILABLE · LAST STATE SHOWN");
                shown = "";
            }
            if (!stopped) setTimeout(refresh, 500);
        }

        document.addEventListener("submit", async event => {
            event.preventDefault();
            event.stopPropagation();
            if (sending) return;
            sending = true;
            const button = element("train-button");
            const name = element("name-input").value;
            button.disabled = true;
            notify(`Training on "${name.trim()}"…`);
            try {
                const response = await fetch("/api/train", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ name })
                });
                const result = await response.json();
                if (!response.ok) throw new Error(result.error);
                notify(`Update ${result.step} applied to the Python model.`);
            } catch (error) {
                if (player.playing) pause();
                notify(`Not trained: ${error.message}`);
            } finally {
                sending = false;
                button.disabled = false;
            }
        }, true);

        refresh();
    })();
</script>
"""


def render_page():
    html = (Path(__file__).resolve().parents[1] / "microgpt_wall.html").read_text(encoding="utf-8")
    head, closing_tag, tail = html.rpartition("</body>")
    if not closing_tag:
        raise RuntimeError("microgpt_wall.html has no closing body tag")
    return (head + LIVE_BRIDGE + closing_tag + tail).encode("utf-8")


def curve_entry(snapshot, input_text=None):
    entry = {
        "step": snapshot["step"],
        "loss": snapshot["loss"],
        "group_stats": {
            name: {"delta": {"rms": stats["delta"]["rms"]}}
            for name, stats in snapshot["group_stats"].items()
        },
    }
    if input_text is not None:
        entry["input_text"] = input_text
    if "loss_after" in snapshot:
        entry["loss_after"] = snapshot["loss_after"]
    return entry


def python_provenance(snapshot, has_tensors=False):
    return {
        "format": "microgpt-wall-snapshot",
        "version": 1,
        "source": "python-training",
        "engine": "python-scalar-autograd",
        "model": None,
        "capture": {
            "type": "training-update",
            "token_count": len(snapshot["tokens"]),
            "stages": [],
            "included": [
                "per-token activations, gradients, QKV, attention, logits and probabilities",
                "block-mean weight and update surfaces",
                *(["every weight before and after the update, with its gradient"] if has_tensors else []),
            ],
            "omitted": ["Adam moments"] if has_tensors else ["full parameter tensors", "Adam moments"],
        },
    }


class LiveDashboard:
    def __init__(self, host="127.0.0.1", port=8765, submit_handler=None):
        dashboard = self

        class Handler(BaseHTTPRequestHandler):
            def send_json(self, status_code, payload):
                content = json.dumps(payload, allow_nan=False).encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(content)

            def do_GET(self):
                if self.path == "/":
                    content = render_page()
                    content_type = "text/html; charset=utf-8"
                elif self.path == "/api/state":
                    content = dashboard.state_bytes
                    content_type = "application/json; charset=utf-8"
                elif self.path == "/api/latest":
                    content = dashboard.latest_bytes
                    content_type = "application/json; charset=utf-8"
                elif urlsplit(self.path).path == "/api/curve":
                    try:
                        start = max(0, int(parse_qs(urlsplit(self.path).query).get("from", ["0"])[0]))
                    except ValueError:
                        self.send_json(400, {"error": "from must be an integer"})
                        return
                    with dashboard.lock:
                        total, entries = len(dashboard.curve), dashboard.curve[start:]
                    self.send_json(200, {"run": dashboard.run, "total": total, "entries": entries})
                    return
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(content)

            def do_POST(self):
                if self.path == "/api/train":
                    if dashboard.submit_handler is None:
                        self.send_json(404, {"error": "interactive training is not enabled"})
                        return
                    try:
                        content_length = int(self.headers.get("Content-Length", "0"))
                    except ValueError:
                        self.send_json(400, {"error": "invalid Content-Length"})
                        return
                    if not 0 < content_length <= 8192:
                        self.send_json(413, {"error": "request body must be between 1 and 8192 bytes"})
                        return
                    try:
                        request = json.loads(self.rfile.read(content_length).decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        self.send_json(400, {"error": "request body must be valid JSON"})
                        return
                    if not isinstance(request, dict) or not isinstance(request.get("name"), str):
                        self.send_json(400, {"error": "request must contain a string name"})
                        return
                    if not dashboard.submit_lock.acquire(blocking=False):
                        self.send_json(409, {"error": "a training update is already in progress"})
                        return
                    try:
                        result = dashboard.submit_handler(request["name"])
                    except ValueError as error:
                        self.send_json(400, {"error": str(error)})
                        return
                    finally:
                        dashboard.submit_lock.release()
                    self.send_json(200, {"status": "trained", "step": result["step"]})
                    return
                if self.path != "/api/stop":
                    self.send_error(404)
                    return
                self.send_response(204)
                self.end_headers()
                dashboard.stop_event.set()
                threading.Thread(target=dashboard.close, daemon=True).start()

            def log_message(self, format_string, *args):
                return

        self.lock = threading.Lock()
        self.submit_lock = threading.Lock()
        self.submit_handler = submit_handler
        self.stop_event = threading.Event()
        # Tells an open page that a restarted server on the same port is a different model.
        self.run = secrets.token_hex(8)
        self.state = {"run": self.run, "status": "starting"}
        self.latest_bytes = self.state_bytes
        self.curve = []
        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def state_bytes(self):
        # Encoded only when asked for: the retained history grows to several megabytes.
        return json.dumps(self.state, allow_nan=False, separators=(",", ":")).encode("utf-8")

    @property
    def url(self):
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}/"

    def publish(self, snapshot, history, events, status="training", metadata=None, tensors=None):
        state = {
            "run": self.run,
            "status": status,
            "snapshot": snapshot,
            "history": list(history),
            "events": list(events),
        }
        if snapshot is not None:
            state["provenance"] = python_provenance(snapshot)
        if metadata:
            state.update(metadata)
        current = {key: value for key, value in state.items() if key != "history"}
        if snapshot is not None and tensors is not None:
            current["tensors"] = tensors
            current["provenance"] = python_provenance(snapshot, has_tensors=True)
        latest = json.dumps(
            current,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        with self.lock:
            self.state = state
            self.latest_bytes = latest
            if snapshot is not None and (not self.curve or self.curve[-1]["step"] < snapshot["step"]):
                self.curve.append(curve_entry(snapshot, state.get("input_text") or snapshot.get("input_text")))

    def close(self):
        self.server.shutdown()
        # Without this the port keeps accepting connections that nobody answers until the process ends.
        self.server.server_close()

    def wait(self):
        try:
            self.stop_event.wait()
        except KeyboardInterrupt:
            pass
        finally:
            self.server.shutdown()
            self.server.server_close()