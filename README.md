# microGPT visualization

| Path | Contents |
| --- | --- |
| `microgpt_wall.html` | The visualization page. Open it directly in a browser. |
| `microgpt_app.py` | Trains the Python model on the dataset and shows the run in the browser. |
| `microgpt_interactive.py` | Trains the Python model on names entered in the browser. |
| `microgpt.py` | Karpathy's program, reformatted; it looks for `input.txt` next to itself. |
| `input.txt` | The names dataset, `names.txt` from https://github.com/karpathy/makemore. |
| `core/` | Python model, training, data collection, event detection and the page's server. |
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
read its value to three digits. Nothing is redrawn while nothing changes. With
"reduce motion" set in the system an update is shown finished at once, and Play
moves in half-second steps.

**Export JSON** saves the current record with every weight before and after the
update, its gradient and the loss history; **Open snapshot** shows it again.
Snapshots record their source, what they include and what they omit. Older
snapshots still open: data they do not contain is named as missing, not drawn as
zero, and an unknown source is labeled as unknown.

The model is a JavaScript port of the algorithm in `microgpt.py`; the HTML does
not execute Python or modify that file. Training here has no fixed end, so the
learning rate stays at 0.01 instead of falling to zero. The model starts fresh
when the page is reloaded, and its weights are not shared with the Python tools
below.

## Optional Python tools

The Python tools are optional and not required by the standalone HTML. They use
`input.txt`; if it is missing, `core/microgpt_training.py` downloads the names
dataset. Two commands serve the same wall as a live view of the Python model:

```sh
python3 microgpt_app.py --steps 100
python3 microgpt_interactive.py
```

Both print the address to open; `--host` and `--port` change it. The first
follows a training run and prints 20 names made up by the trained model; the
second trains the model on names entered in the page. **Stop dashboard** on the
page or Ctrl+C ends either one, also in the middle of a run.

The server adds a small polling script to the page it sends, so
`microgpt_wall.html` itself still makes no network calls. If you replay or step
back during a run, the picture stays on that update until you return to the end.
The label at the top names the source of the data:
`LOCAL MODEL · BROWSER PORT`, `PYTHON MODEL`, `SAMPLE DEMO · SYNTHETIC DATA`, or
`SOURCE UNKNOWN`; the last two are repeated on every panel.

## Tests

```sh
python3 -m unittest discover
```

The tests of the page's script need Node.js and are skipped without it. Node.js
is only needed for development tests, not to open the HTML.

Source: https://gist.github.com/karpathy/8627fe009c40f57531cb18360106ce95
