"""Checks both color themes of the page: same variables, readable text, and signs that stay apart at small values."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest


HTML = (Path(__file__).resolve().parents[1] / "microgpt_wall.html").read_text(encoding="utf-8")


def variables(selector):
    block = HTML[HTML.index(selector + " {"):]
    return dict(re.findall(r"--([a-z-]+): (#[0-9a-f]{6});", block[:block.index("}")]))


THEMES = {"graphite": variables(":root"), "paper": variables(':root[data-theme="paper"]')}


def luminance(color):
    channels = [int(color[start:start + 2], 16) / 255 for start in (1, 3, 5)]
    red, green, blue = [value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in channels]
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast(first, second):
    high, low = sorted((luminance(first), luminance(second)), reverse=True)
    return (high + 0.05) / (low + 0.05)


class ThemeTests(unittest.TestCase):
    def test_both_themes_define_every_color_the_canvases_read(self):
        names = set(re.findall(r'"([a-z-]+)"', re.search(r"const colorNames = \[(.*?)\]", HTML, re.S).group(1)))
        for theme, colors in THEMES.items():
            with self.subTest(theme=theme):
                self.assertEqual(set(colors), names | {"base"})

    def test_text_and_marks_are_readable(self):
        minimum = {
            ("ink", "panel"): 7, ("ink", "base"): 7, ("muted", "panel"): 4.5, ("muted", "base"): 4.5,
            ("accent", "panel"): 4.5, ("accent", "base"): 4.5, ("on-accent", "accent"): 4.5, ("ink", "read"): 4.5,
            ("positive", "panel"): 3, ("negative", "panel"): 3, ("bar", "panel"): 3, ("edge", "panel"): 3,
        }
        for theme, colors in THEMES.items():
            for (front, back), least in minimum.items():
                with self.subTest(theme=theme, front=front, back=back):
                    self.assertGreaterEqual(contrast(colors[front], colors[back]), least)

    def test_script_has_no_colors_of_its_own(self):
        script = HTML[HTML.index("<script>"):]
        self.assertEqual(set(re.findall(r"#[0-9a-fA-F]{6}\b", script)), set())
        self.assertNotIn("rgba(", script)

    def test_neutral_shades_belong_to_their_theme(self):
        for theme, colors in THEMES.items():
            with self.subTest(theme=theme):
                empty = contrast(colors["zero"], colors["panel"])
                self.assertTrue(1.1 < empty < 1.6, f"an empty cell must be visible but quiet, not {empty:.2f}:1")
                self.assertGreater(contrast(colors["strong"], colors["well"]), 7, "0% and 100% attention must be far apart")

    @unittest.skipUnless(shutil.which("node"), "Node.js is required to run the page's color functions")
    def test_switching_changes_every_color_and_keeps_the_meaning_of_signs(self):
        """Runs the page's own color and switch code against a minimal stand-in for the browser."""
        colors_code = HTML[HTML.index("        const channels = hex"):HTML.index("        function number(value) {")]
        switch_code = HTML[HTML.index("        const themeKey = "):HTML.index("        new ResizeObserver(")]
        paper_name = re.search(r':root\[data-theme="(\w+)"\] \{', HTML).group(1)
        harness = f"""
const {{ themes, paperName }} = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
const root = {{ dataset: {{}} }}, document = {{ documentElement: root }}, texts = {{}}, stored = {{}}, colors = {{}};
let press = null, painted = 0;
const element = () => ({{ addEventListener: (_, action) => {{ press = action; }} }}), setText = (id, value) => {{ texts[id] = value; }};
const paint = () => {{ painted++; }}, localStorage = {{ getItem: key => stored[key] ?? null, setItem: (key, value) => {{ stored[key] = value; }} }};
// Like the style sheet: everything except the light view's own selector gets the dark colors.
const getComputedStyle = () => ({{ getPropertyValue: name => (root.dataset.theme === paperName ? themes.paper : themes.graphite)[name.slice(2)] ?? "" }});
{colors_code}
{switch_code}
const hue = hex => {{ const [, a, b] = toLab(hex); return (Math.atan2(b, a) * 180 / Math.PI + 360) % 360; }};
const apart = (one, two) => Math.hypot(...toLab(one).map((value, axis) => value - toLab(two)[axis])) * 100;
const look = () => {{
    const light = Array.from({{ length: 21 }}, (_, step) => toLab(signColor(step / 20, 1))[0]);
    return {{
        label: texts.theme, panel: colors.panel, onAccent: colors.onAccent, painted, saved: stored[themeKey] ?? null,
        ends: [signColor(0, 1), signColor(1, 1), signColor(-1, 1), amountColor(0), amountColor(1)],
        plus: [1, 0.15].map(share => hue(signColor(share, 1))), minus: [1, 0.15].map(share => hue(signColor(-share, 1))),
        apart: apart(signColor(0.15, 1), signColor(-0.15, 1)),
        uneven: Math.max(...light.map((value, index) => Math.abs(value - (light[0] + (light[20] - light[0]) * index / 20))))
    }};
}};
const states = [look()];
press(); states.push(look());
press(); states.push(look());
process.stdout.write(JSON.stringify(states));"""
        done = subprocess.run(
            ["node", "-e", harness], input=json.dumps({"themes": THEMES, "paperName": paper_name}),
            text=True, capture_output=True, timeout=20,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        states = json.loads(done.stdout)
        self.assertEqual([state["label"] for state in states], ["Light view", "Dark view", "Light view"])
        self.assertEqual([state["painted"] for state in states], [0, 1, 2], "a switch must redraw the canvases")
        self.assertEqual([state["saved"] for state in states], [None, "paper", "graphite"])
        for state, theme in zip(states, ("graphite", "paper", "graphite")):
            colors = THEMES[theme]
            with self.subTest(theme=theme):
                self.assertEqual((state["panel"], state["onAccent"]), (colors["panel"], colors["on-accent"]))
                self.assertEqual(state["ends"], [colors[name] for name in ("zero", "positive", "negative", "well", "strong")])
                for hue in state["plus"]:
                    self.assertTrue(235 < hue < 275, f"+ must be blue, also when weak, not hue {hue:.0f}")
                for hue in state["minus"]:
                    self.assertTrue(20 < hue < 65, f"- must be orange, also when weak, not hue {hue:.0f}")
                self.assertGreater(state["apart"], 9, "+ and - must be tellable apart at 15% of the scale")
                self.assertLess(state["uneven"], 0.01, "lightness must follow the size of the value")


if __name__ == "__main__":
    unittest.main()
