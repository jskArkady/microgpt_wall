# microGPT visualization

| Path | Contents |
| --- | --- |
| `microgpt_wall.html` | The visualization page. Open it directly in a browser. |
| `microgpt_app.py`, `microgpt_interactive.py` | Commands for the Python model. |
| `microgpt.py` | The original program, unmodified. |
| `input.txt` | The names dataset. |
| `core/` | Model, training, data collection and display code shared by the commands. |
| `tests/` | Unit tests. |
| `prompts/` | The requests behind versions 1 to 5. |

## Primary: standalone HTML

Open `microgpt_wall.html` directly in a browser. It works as a local file:
there is no web server to start, no Python runtime required, and no network or
external assets are used. The initial view is synthetic sample data, and every
panel says so.

- **Run one update** trains the page's own model on the name you enter
  (`a`–`z`, up to 15 letters). The whole update is calculated first, then its
  record is replayed: each letter through the network, the loss,
  backpropagation, Adam, and the prediction with the new weights.
- **Train 100 names** runs 100 real updates in a few seconds, on names sampled
  from `input.txt` and built into the page. The button becomes **Stop**.
- **Play / Pause, ◀ ▶ and the track** move through the recorded update. Drag the
  track, or focus it and use the arrow keys (Page Up / Page Down: one letter).

| Panel | What it draws |
| --- | --- |
| Signal path | `weight × input` for every link, using the weights before the update. The terms add up to the recorded values; the 60 strongest links per step are drawn. |
| Attention | Letter by letter for each head, on one fixed 0–100% scale. |
| Weights | All 4,192 parameters, one cell each: value, change in this update, or gradient. The 1% that moved most is outlined. |
| Learning | Loss of every update against random guessing (ln 27 = 3.30), and step and gradient size for all nine matrices. |
| Prediction | Next-letter probabilities, before and after the update. |

Blue is positive, orange is negative, and stronger color means a larger value.
Lime (violet in the light view) marks only the current position. **Light view**
at the top switches to a white page for bright rooms and projectors, and
**Dark view** switches back; the browser remembers the choice.

Point at any mark, or focus a panel and use the arrow keys, to
read its exact value. Nothing is redrawn while nothing changes, and with
"reduce motion" set in the system the page does not animate.

**Export JSON** saves the current record with every weight before and after the
update, its gradient and the loss history; **Open snapshot** shows it again.
Snapshots record their source, model configuration, included trace, and omitted
data. Older snapshots still open: data they do not contain is named as missing,
not drawn as zero, and an unknown source is labeled as unknown.

The model is a JavaScript port of the algorithm in `microgpt.py`; the HTML does
not execute Python or modify that original file. It starts fresh when the page
is reloaded, and its weights are not shared with the Python tools below.

## Optional Python tools

The Python model and visualization scripts are optional reference/experiment
tools, not required by the standalone HTML. Python tools use `input.txt`;
if it is missing, `core/microgpt_training.py` downloads the names dataset.

Two commands serve the same wall as a live view of the Python model:

```sh
python3 microgpt_app.py reality --steps 100 --dashboard
python3 microgpt_interactive.py
```

The first follows a training run; the second trains the Python model on names
entered in the page. The server adds a small polling script to the page it
sends, so `microgpt_wall.html` itself still makes no network calls. If you
replay or step back during a run, the picture stays on that update until you
return to the end. The label at the top names the source of the data:
`LOCAL MODEL · BROWSER PORT`, `PYTHON MODEL`, `SAMPLE DEMO · SYNTHETIC DATA`, or
`SOURCE UNKNOWN`; the last two are repeated on every panel.

Terminal visualization variants share one entry point:

```sh
python3 microgpt_app.py reality --steps 100
```

Choose `live`, `evolved`, `space`, `observatory`, or `reality`; run
`python3 microgpt_app.py <variant> --help` for variant-specific options.

## Tests

```sh
python3 -m unittest discover
```

The standalone HTML and Python model parity test uses Node.js when available.
Node.js is only needed for development tests, not to open the HTML.

Source: https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95
