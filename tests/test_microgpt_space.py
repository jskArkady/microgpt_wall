import math
import unittest
from types import SimpleNamespace

from core.microgpt_reality_viz import LivingSpaceRenderer, SpaceRasterizer, StateCollector


class SpaceRasterizerTests(unittest.TestCase):
    def test_projection_is_stable_and_camera_rotation_changes_view_only(self):
        point = (0.8, -0.3, 0.4)
        camera = SpaceRasterizer(80, 24, yaw=0.0, pitch=0.0)
        first = camera.project(point)
        self.assertEqual(first, camera.project(point))
        rotated = SpaceRasterizer(80, 24, yaw=0.5, pitch=0.0).project(point)
        self.assertNotEqual(first[:2], rotated[:2])

    def test_depth_buffer_keeps_nearer_surface(self):
        raster = SpaceRasterizer(21, 11, yaw=0.0, pitch=0.0, zoom=1.0, perspective=False)
        raster.point((0.0, 0.0, 0.8), "N")
        raster.point((0.0, 0.0, -0.8), "F")
        x, y, _ = raster.project((0.0, 0.0, 0.0))
        self.assertEqual(raster.chars[round(y)][round(x)], "N")

    def test_triangle_and_wireframe_rasterize_to_characters(self):
        raster = SpaceRasterizer(30, 16, yaw=0.0, pitch=0.0, perspective=False)
        vertices = [(-0.7, -0.5, 0), (0.7, -0.5, 0), (0.0, 0.6, 0)]
        raster.triangle(*vertices, "#")
        raster.line(vertices[0], vertices[1], "=")
        self.assertIn("#", "".join("".join(row) for row in raster.chars))
        self.assertIn("=", "".join("".join(row) for row in raster.chars))


class LivingSpaceTests(unittest.TestCase):
    def setUp(self):
        self.state = {
            "wte": self.matrix(3, 16),
            "wpe": self.matrix(3, 16),
            "lm_head": self.matrix(3, 16),
            "layer0.attn_wq": self.matrix(16, 16),
            "layer0.attn_wk": self.matrix(16, 16),
            "layer0.attn_wv": self.matrix(16, 16),
            "layer0.attn_wo": self.matrix(16, 16),
            "layer0.mlp_fc1": self.matrix(64, 16),
            "layer0.mlp_fc2": self.matrix(16, 64),
        }
        self.params = [
            parameter
            for matrix in self.state.values()
            for row in matrix
            for parameter in row
        ]
        self.collector = StateCollector(
            self.state,
            self.params,
            history_size=4,
            surface_size=8,
            smoothing=0.5,
        )

    @staticmethod
    def matrix(rows, columns):
        return [
            [SimpleNamespace(data=((row - column) % 7 - 3) / 10, grad=0.01 * (row + 1)) for column in range(columns)]
            for row in range(rows)
        ]

    @staticmethod
    def node(value, gradient=0.0):
        return SimpleNamespace(data=value, grad=gradient)

    def make_snapshot(self):
        token_trace = []
        last_event = None
        for position in range(3):
            stages = [
                [self.node(0.1 * (index - 4), 0.03 * (index - 3)) for index in range(size)]
                for size in (16, 16, 16, 16, 64, 16)
            ]
            qkv = [{
                key: [self.node(0.02 * (index - 6), 0.001 * (index - 3)) for index in range(16)]
                for key in ("q", "k", "v")
            }]
            attention_logits = [[
                [self.node(0.1), self.node(-0.1), self.node(0.05)]
                for _ in range(4)
            ]]
            attention_probabilities = [[
                [self.node(0.5, 0.1), self.node(0.3, -0.05), self.node(0.2, -0.05)]
                for _ in range(4)
            ]]
            self.collector.capture_forward(
                position,
                position,
                stages,
                qkv,
                [self.node(0.1), self.node(0.2), self.node(0.3)],
                attention_logits,
                attention_probabilities,
            )
            self.collector.capture_prediction(
                2, [self.node(0.2), self.node(0.3), self.node(0.5)]
            )
            token_trace.append((stages, qkv))
            last_event = (attention_logits, attention_probabilities)

        self.collector.capture_backward(self.node(0.8), 0.005)
        self.state["layer0.attn_wq"][0][0].data += 0.2
        count = len(self.params)
        return self.collector.finish_update(1, [0.2] * count, [0.04] * count)

    def test_forward_weight_and_post_update_samples_are_separately_synchronized(self):
        snapshot = self.make_snapshot()
        before = snapshot["forward_weights"]["layer0.attn_wq"]["values"][0][0]
        after = snapshot["post_update_weights"]["layer0.attn_wq"]["values"][0][0]
        gradient = snapshot["sampled_gradients"]["layer0.attn_wq"]["values"][0][0]
        self.assertAlmostEqual(after - before, 0.2)
        self.assertAlmostEqual(gradient, 0.01)
        self.assertEqual(len(snapshot["tokens"]), 3)
        self.assertEqual(len(snapshot["last"]["attention_probabilities"][0]), 4)

    def test_living_space_renders_deterministically_without_mutating_model_or_time(self):
        snapshot = self.make_snapshot()
        renderer = LivingSpaceRenderer(
            self.collector,
            ["a", "b", "c"],
            4,
            mode="universe",
            view="space",
            color=False,
            reduced_motion=True,
        )
        before = [parameter.data for parameter in self.params]
        first = renderer._render_space(snapshot)
        first_canvas = renderer.last_raster.lines()
        second = renderer._render_space(snapshot)
        second_canvas = renderer.last_raster.lines()
        self.assertEqual(first_canvas, second_canvas)
        self.assertIn("NEURAL UNIVERSE", first)
        self.assertIn("surface", first.lower())
        self.assertTrue(any(line.strip() for line in first_canvas))
        self.assertEqual([parameter.data for parameter in self.params], before)
        self.assertEqual(self.collector.update_count, 1)

    def test_spatial_modes_and_preserved_panel_view_render(self):
        snapshot = self.make_snapshot()
        renderer = LivingSpaceRenderer(
            self.collector,
            ["a", "b", "c"],
            4,
            mode="universe",
            color=False,
            reduced_motion=True,
        )
        for mode in renderer.MODES:
            renderer.mode = mode
            frame = renderer._render_space(snapshot)
            self.assertIn(mode, frame)
        renderer.mode = "universe"
        renderer.view = "panels"
        panel_frame = renderer._render_space(snapshot)
        self.assertIn("NEURAL ORGANISM", panel_frame)

    def test_camera_and_view_controls_do_not_change_model_data(self):
        snapshot = self.make_snapshot()
        renderer = LivingSpaceRenderer(self.collector, ["a", "b", "c"], 4, color=False)
        initial_weights = [parameter.data for parameter in self.params]
        initial_yaw = renderer.yaw
        renderer._handle_key("d")
        renderer._handle_key("f")
        renderer._handle_key("v")
        renderer._handle_key("b")
        self.assertNotEqual(renderer.yaw, initial_yaw)
        self.assertEqual(renderer.projection, "orthographic")
        self.assertEqual(renderer.view, "panels")
        self.assertFalse(renderer.blink)
        self.assertEqual([parameter.data for parameter in self.params], initial_weights)


if __name__ == "__main__":
    unittest.main()
