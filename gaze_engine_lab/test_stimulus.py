"""Windowless checks for the calibration themes: paths, pixels, painter state."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import math
import unittest
from unittest.mock import patch

import numpy as np
from PyQt6.QtGui import QColor, QImage, QPainter, QPen

from . import stimulus

W, H = 640, 400
PAIRS = (
    ((0.09, 0.12), (0.91, 0.88)),
    ((0.91, 0.12), (0.09, 0.88)),
    ((0.08, 0.13), (0.92, 0.13)),
    ((0.86, 0.90), (0.86, 0.10)),
    ((0.5, 0.5), (0.5, 0.5)),
    ((0.0, 0.0), (1.0, 1.0)),
    ((1.0, 0.0), (0.0, 1.0)),
    ((0.04, 0.04), (0.96, 0.04)),
    ((0.5, 0.99), (0.52, 0.02)),
)
_PREVIOUS, _TARGET = (0.14, 0.22), (0.84, 0.76)


def _luma(r, g, b):
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


BG_LUMA = _luma(52, 70, 86)


def _frame(style, previous, target, progress, index=0, total=9, w=W, h=H):
    image = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(QColor(stimulus.BACKGROUND))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    stimulus.draw(painter, w, h, style, previous, target, progress, index, total)
    painter.end()
    return image


def _rgb(image):
    w, h = image.width(), image.height()
    data = np.frombuffer(image.constBits().asstring(w * h * 4), dtype=np.uint8).reshape(h, w, 4)
    return data[..., [2, 1, 0]].astype(np.int32)


def _luma_map(rgb):
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def _mean_abs_diff(first, second):
    return float(np.abs(_rgb(first) - _rgb(second)).mean())


def _window(rgb, cx, cy, half):
    h, w = rgb.shape[:2]
    x0, x1 = max(0, int(round(cx - half))), min(w, int(round(cx + half)) + 1)
    y0, y1 = max(0, int(round(cy - half))), min(h, int(round(cy + half)) + 1)
    return rgb[y0:y1, x0:x1]


def _accent(rgb, cx, cy, half):
    """Count and mean R-B of bright, coloured pixels inside a target window."""
    tile = _window(rgb, cx, cy, half)
    high, low = tile.max(axis=2), tile.min(axis=2)
    mask = ((high - low) > 45) & (_luma_map(tile) > 110)
    count = int(mask.sum())
    if count == 0:
        return 0, None
    return count, float((tile[..., 0] - tile[..., 2])[mask].mean())


def _platform_run(image, py):
    rgb = _rgb(image)
    y = int(round(py))
    rows = rgb[max(0, y - 1): y + 2]
    on = ((_luma_map(rows) > 95) & ((rows.max(axis=2) - rows.min(axis=2)) > 35)).any(axis=0)
    best_start = best_len = 0
    start = None
    for x, flag in enumerate(list(on) + [False]):
        if flag and start is None:
            start = x
        elif not flag and start is not None:
            if x - start > best_len:
                best_start, best_len = start, x - start
            start = None
    return best_start, best_len


class SpyPainter:
    """Forwards to a real QPainter while counting save/restore and calls."""

    def __init__(self, painter):
        self._painter = painter
        self.depth = self.peak = self.saves = self.restores = 0
        self.calls = []

    def save(self):
        self.saves += 1
        self.depth += 1
        self.peak = max(self.peak, self.depth)
        self.calls.append("save")
        return self._painter.save()

    def restore(self):
        self.restores += 1
        self.depth -= 1
        self.calls.append("restore")
        return self._painter.restore()

    def __getattr__(self, name):
        attribute = getattr(self._painter, name)
        if not callable(attribute):
            return attribute

        def recorded(*args, **kwargs):
            self.calls.append(name)
            return attribute(*args, **kwargs)

        return recorded


class TrajectoryTests(unittest.TestCase):
    def test_public_names(self):
        self.assertEqual(stimulus.STYLES, ("trail", "blocks"))
        self.assertEqual(stimulus.DEFAULT_STYLE, "trail")
        self.assertEqual(stimulus.BACKGROUND, "#344656")

    def test_endpoints_match_previous_and_target_exactly(self):
        for style in stimulus.STYLES:
            for w, h in ((640, 400), (1280, 720), (1920, 1080)):
                for previous, target in PAIRS:
                    start = stimulus.ball_position(w, h, previous, target, 0.0, style)
                    end = stimulus.ball_position(w, h, previous, target, 1.0, style)
                    self.assertAlmostEqual(start[0], previous[0] * w, places=9)
                    self.assertAlmostEqual(start[1], previous[1] * h, places=9)
                    self.assertAlmostEqual(end[0], target[0] * w, places=9)
                    self.assertAlmostEqual(end[1], target[1] * h, places=9)
                    arrays = stimulus.ball_position(
                        np.float64(w), np.float64(h), np.array(previous), np.array(target), 0.5, style
                    )
                    self.assertTrue(0.0 <= arrays[0] <= w and 0.0 <= arrays[1] <= h)

    def test_progress_is_clamped_and_unknown_style_falls_back(self):
        previous, target = (0.2, 0.3), (0.8, 0.7)
        for style in stimulus.STYLES:
            start = stimulus.ball_position(W, H, previous, target, 0.0, style)
            end = stimulus.ball_position(W, H, previous, target, 1.0, style)
            for low in (-0.5, float("nan"), None, "bad"):
                self.assertEqual(stimulus.ball_position(W, H, previous, target, low, style), start)
            for high in (1.7, 99, float("inf")):
                self.assertEqual(stimulus.ball_position(W, H, previous, target, high, style), end)
        self.assertEqual(
            stimulus.ball_position(W, H, previous, target, 0.4, "unknown"),
            stimulus.ball_position(W, H, previous, target, 0.4, "trail"),
        )
        self.assertEqual(
            stimulus.ball_position(W, H, previous, target, 0.4, None),
            stimulus.ball_position(W, H, previous, target, 0.4, "trail"),
        )

    def test_missing_previous_starts_from_target(self):
        target = (0.7, 0.4)
        for style in stimulus.STYLES:
            start = stimulus.ball_position(W, H, None, target, 0.0, style)
            self.assertAlmostEqual(start[0], target[0] * W, places=9)
            self.assertAlmostEqual(start[1], target[1] * H, places=9)
            mid = stimulus.ball_position(W, H, None, target, 0.5, style)
            self.assertGreater(abs(mid[1] - target[1] * H), 8.0)
            self.assertTrue(0.0 <= mid[0] <= W and 0.0 <= mid[1] <= H)

    def test_path_stays_on_screen_and_moves_smoothly(self):
        w, h = 1280, 720
        for style in stimulus.STYLES:
            for previous, target in PAIRS + (((-0.3, 0.2), (1.4, 0.8)),):
                last = stimulus.ball_position(w, h, previous, target, 0.0, style)
                self.assertTrue(0.0 <= last[0] <= w and 0.0 <= last[1] <= h)
                step = 0.0
                for i in range(1, 201):
                    point = stimulus.ball_position(w, h, previous, target, i / 200, style)
                    self.assertTrue(0.0 <= point[0] <= w, (style, previous, target, i, point))
                    self.assertTrue(0.0 <= point[1] <= h, (style, previous, target, i, point))
                    step = max(step, math.hypot(point[0] - last[0], point[1] - last[1]))
                    last = point
                self.assertLess(step, 0.02 * w, (style, previous, target))

    def test_styles_arc_and_trail_style_bounces(self):
        w, h = 1280, 720
        previous, target = (0.1, 0.7), (0.9, 0.7)
        line = 0.7 * h
        samples = {}
        for style in stimulus.STYLES:
            offsets = [
                stimulus.ball_position(w, h, previous, target, i / 400, style)[1] - line
                for i in range(1, 400)
            ]
            samples[style] = offsets
            self.assertGreater(max(abs(value) for value in offsets), 0.03 * h, style)
        self.assertLess(min(samples["trail"]), -0.03 * h)  # hops upwards on a free screen

        def turns(values):
            velocity = [b - a for a, b in zip(values, values[1:])]
            return sum(1 for a, b in zip(velocity, velocity[1:]) if a * b < 0)

        self.assertEqual(turns(samples["trail"]), 5)  # three hops: up-down five times
        self.assertEqual(turns(samples["blocks"]), 1)  # one arc

    def test_edge_targets_turn_the_hop_into_free_space(self):
        w, h = 640, 400
        for style in stimulus.STYLES:
            for edge in (0.02, 0.98):
                previous, target = (0.2, edge), (0.8, edge)
                ys = [stimulus.ball_position(w, h, previous, target, i / 100, style)[1] for i in range(101)]
                self.assertTrue(all(0.0 <= y <= h for y in ys), style)
                self.assertGreater(max(abs(y - edge * h) for y in ys), 8.0, style)


class RenderTests(unittest.TestCase):
    def test_ball_is_visible_at_its_path_position(self):
        for style in stimulus.STYLES:
            for index, progress in ((0, 0.0), (1, 0.3), (2, 0.55), (3, 0.8), (4, 0.97)):
                rgb = _rgb(_frame(style, _PREVIOUS, _TARGET, progress, index))
                x, y = stimulus.ball_position(W, H, _PREVIOUS, _TARGET, progress, style)
                cx, cy = round(x), round(y)
                self.assertGreater(_luma_map(rgb)[cy, cx], BG_LUMA + 100, (style, index, progress))
                around = _luma_map(rgb[cy - 4: cy + 5, cx - 4: cx + 5])
                self.assertGreater(float(around.max()), 235.0, (style, index, progress))
                self.assertGreater(_mean_abs_diff(_frame(style, _PREVIOUS, _TARGET, 1.0, index),
                                                  _frame(style, _PREVIOUS, _TARGET, progress, index)), 0.0)

    def test_background_far_from_the_path_stays_untouched(self):
        previous, target = (0.25, 0.72), (0.68, 0.66)
        corners = ((4, 4), (W - 5, 4), (W // 2, 4), (4, H // 2), (W - 5, H // 2), (W - 5, H - 4))
        base = np.array([0x34, 0x46, 0x56])
        for style in stimulus.STYLES:
            for step in range(21):
                rgb = _rgb(_frame(style, previous, target, step / 20, 2, 9))
                for x, y in corners:
                    self.assertTrue(np.array_equal(rgb[y, x], base), (style, step, x, y, rgb[y, x]))

    def test_no_text_is_drawn_in_any_state(self):
        for style in stimulus.STYLES:
            for progress in (0.0, 0.37, 0.9, 1.0):
                image = QImage(240, 160, QImage.Format.Format_ARGB32_Premultiplied)
                image.fill(QColor(stimulus.BACKGROUND))
                painter = QPainter(image)
                spy = SpyPainter(painter)
                stimulus.draw(spy, 240, 160, style, (0.2, 0.3), (0.8, 0.7), progress, 3, 9)
                painter.end()
                for forbidden in ("drawText", "drawStaticText", "drawPixmap", "drawImage"):
                    self.assertNotIn(forbidden, spy.calls, (style, progress))
                self.assertEqual(spy.depth, 0)

    def test_brightness_changes_smoothly_without_full_screen_flash(self):
        w, h = 480, 300
        cases = (((0.12, 0.2), (0.86, 0.74), 1), ((0.8, 0.8), (0.2, 0.24), 2), ((0.5, 0.5), (0.5, 0.5), 3))
        for style in stimulus.STYLES:
            for previous, target, index in cases:
                means = [
                    float(_luma_map(_rgb(_frame(style, previous, target, step / 100, index, 9, w, h))).mean())
                    for step in range(101)
                ]
                self.assertLess(max(means), BG_LUMA + 6.0, (style, previous, target))
                jumps = [abs(b - a) for a, b in zip(means, means[1:])]
                self.assertLess(max(jumps), 1.5, (style, previous, target, jumps.index(max(jumps))))

    def test_progress_one_leaves_static_scenery_without_the_ball(self):
        with patch.object(stimulus, "_trail_orb", wraps=stimulus._trail_orb) as orb, \
                patch.object(stimulus, "_block_ball", wraps=stimulus._block_ball) as ball, \
                patch.object(stimulus, "_intact_block", wraps=stimulus._intact_block) as tile, \
                patch.object(stimulus, "_burst", wraps=stimulus._burst) as burst, \
                patch.object(stimulus, "_shards", wraps=stimulus._shards) as shards:
            for style in stimulus.STYLES:
                for index in (0, 1, 4):
                    first = _frame(style, (0.15, 0.2), (0.75, 0.7), 1.0, index)
                    second = _frame(style, (0.15, 0.2), (0.75, 0.7), 1.0, index)
                    self.assertTrue(np.array_equal(_rgb(first), _rgb(second)), style)
                    center = _rgb(first)[round(0.7 * H), round(0.75 * W)]
                    self.assertLess(_luma(*center), 140.0, (style, index))
                    self.assertLess(int(center.min()), 150, (style, index))
            orb.assert_not_called()
            ball.assert_not_called()
            tile.assert_not_called()
            burst.assert_not_called()
            self.assertGreaterEqual(shards.call_count, 3)
            self.assertTrue(all(call.args[8] == 1.0 for call in shards.call_args_list))
            for style in stimulus.STYLES:
                _frame(style, (0.15, 0.2), (0.75, 0.7), 0.6, 2)
            self.assertEqual(orb.call_count, 1)
            self.assertEqual(ball.call_count, 1)

    def test_landing_hands_over_to_the_static_scenery_gently(self):
        for style in stimulus.STYLES:
            settled = _rgb(_frame(style, _PREVIOUS, _TARGET, 1.0, 1))
            for progress in (0.95, 0.985, 0.995, 0.999):
                before = _rgb(_frame(style, _PREVIOUS, _TARGET, progress, 1))
                self.assertLess(float(np.abs(before - settled).mean()), 0.6, (style, progress))

    def test_style_aliases_select_the_same_picture(self):
        groups = {
            "trail": ("trail", "Trail", " glow ", "ball", "bounce", "comet", "шарик", "след", 0, "0", None, "?"),
            "blocks": ("blocks", "BLOCKS", "block", "bricks", "breaker", "блоки", "кирпичи", 1, "1"),
        }
        for canonical, aliases in groups.items():
            expected = _rgb(_frame(canonical, (0.2, 0.3), (0.8, 0.7), 0.45, 2, 9))
            for alias in aliases:
                self.assertEqual(stimulus.style_key(alias), canonical, alias)
                actual = _rgb(_frame(alias, (0.2, 0.3), (0.8, 0.7), 0.45, 2, 9))
                self.assertTrue(np.array_equal(actual, expected), alias)

    def test_index_and_total_change_only_the_scenery(self):
        for style in stimulus.STYLES:
            for progress in (0.3, 1.0):
                first = _rgb(_frame(style, (0.2, 0.3), (0.8, 0.7), progress, 0, 9))
                next_one = _rgb(_frame(style, (0.2, 0.3), (0.8, 0.7), progress, 1, 9))
                self.assertFalse(np.array_equal(first, next_one), (style, progress))
            # the palette cycles with the fixation index (the rail pips change separately)
            period = len(stimulus._ORB_PALETTES if style == "trail" else stimulus._BLOCK_PALETTE)
            repeat = _window(_rgb(_frame(style, (0.2, 0.3), (0.8, 0.7), 0.3, period, 9)), 0.8 * W, 0.7 * H, 70)
            first = _window(_rgb(_frame(style, (0.2, 0.3), (0.8, 0.7), 0.3, 0, 9)), 0.8 * W, 0.7 * H, 70)
            self.assertTrue(np.array_equal(repeat, first), style)
            for index, total in ((-3, 0), (99, 1), (2, 500), ("x", "y"), (1.9, 2.9)):
                image = _frame(style, (0.2, 0.3), (0.8, 0.7), 0.5, index, total)
                self.assertEqual(image.size(), _frame(style, (0.2, 0.3), (0.8, 0.7), 0.5).size())

    def test_block_breaks_after_the_ball_reaches_it(self):
        half = stimulus._block_half(W, H)
        area = (2 * half) ** 2
        previous, target = (0.15, 0.2), (0.75, 0.7)
        tx, ty = target[0] * W, target[1] * H
        for index in range(len(stimulus._BLOCK_PALETTE)):
            main, _light = stimulus._BLOCK_PALETTE[index]
            before = _accent(_rgb(_frame("blocks", previous, target, 0.12, index)), tx, ty, half)
            after = _accent(_rgb(_frame("blocks", previous, target, 1.0, index)), tx, ty, half)
            self.assertGreater(before[0] / area, 0.7, index)
            self.assertGreater(after[0] / area, 0.005, index)
            self.assertLess(after[0] / area, 0.35, index)
            self.assertLess(after[0] / before[0], 0.3, index)
            self.assertLess(abs(before[1] - (main[0] - main[2])), 50.0, index)

    def test_previous_block_is_already_broken_and_repeats_do_not_stack(self):
        half = stimulus._block_half(W, H)
        area = (2 * half) ** 2
        # index 2 is aqua, its predecessor was amber
        previous, target = (0.15, 0.7), (0.85, 0.25)
        rgb = _rgb(_frame("blocks", previous, target, 0.05, 2))
        old_count, old_rb = _accent(rgb, previous[0] * W, previous[1] * H, half)
        new_count, new_rb = _accent(rgb, target[0] * W, target[1] * H, half)
        self.assertIsNotNone(old_rb)
        self.assertLess(old_count / area, 0.35)
        self.assertGreater(new_count / area, 0.7)
        self.assertLess(new_rb, -60.0)
        # the same point twice in a row shows one fresh aqua block, not amber wreckage
        rgb = _rgb(_frame("blocks", (0.5, 0.5), (0.5, 0.5), 0.1, 2))
        count, rb = _accent(rgb, 0.5 * W, 0.5 * H, half)
        self.assertGreater(count / area, 0.7)
        self.assertLess(rb, -60.0)

    def test_automatic_platform_glides_under_the_ball_and_waits_at_target(self):
        w, h = 800, 500
        width, _height, py = stimulus._platform_metrics(w, h)
        low, high = width / 2.0 + 6.0, w - width / 2.0 - 6.0
        cases = (((0.12, 0.3), (0.88, 0.6)), ((0.88, 0.3), (0.02, 0.6)), ((0.5, 0.5), (0.5, 0.5)))
        for previous, target in cases:
            centers = []
            for progress in (0.0, 0.25, 0.5, 0.75, 1.0):
                image = _frame("blocks", previous, target, progress, 2, 9, w, h)
                start, length = _platform_run(image, py)
                self.assertGreater(length, 0.8 * width, progress)
                self.assertLess(length, 1.25 * width, progress)
                center = start + length / 2.0
                ball_x = stimulus.ball_position(w, h, previous, target, progress, "blocks")[0]
                self.assertAlmostEqual(center, min(max(ball_x, low), high), delta=2.0)
                centers.append(center)
            heading = 1 if target[0] > previous[0] else -1 if target[0] < previous[0] else 0
            self.assertTrue(all((b - a) * heading >= -0.5 for a, b in zip(centers, centers[1:])))

    def test_robust_to_sizes_inputs_and_painter_state(self):
        # painter state survives a frame, save/restore are balanced
        for style in stimulus.STYLES:
            for progress in (0.0, 0.37, 1.0):
                image = QImage(96, 64, QImage.Format.Format_ARGB32_Premultiplied)
                image.fill(QColor(stimulus.BACKGROUND))
                painter = QPainter(image)
                painter.setPen(QPen(QColor("#ff0000"), 3))
                painter.setBrush(QColor("#00ff00"))
                painter.setOpacity(0.7)
                hints = painter.renderHints()
                spy = SpyPainter(painter)
                stimulus.draw(spy, 96, 64, style, (0.2, 0.3), (0.8, 0.7), progress, 1, 9)
                self.assertEqual(spy.depth, 0)
                self.assertEqual(spy.saves, spy.restores)
                self.assertEqual(spy.peak, 1)
                self.assertEqual(painter.pen().color().name(), "#ff0000")
                self.assertEqual(painter.pen().width(), 3)
                self.assertEqual(painter.brush().color().name(), "#00ff00")
                self.assertAlmostEqual(painter.opacity(), 0.7, places=6)
                self.assertEqual(painter.renderHints(), hints)
                self.assertTrue(painter.isActive())
                painter.end()

        # unusable arguments never draw and still restore the painter
        image = QImage(32, 32, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(QColor(stimulus.BACKGROUND))
        painter = QPainter(image)
        for style in stimulus.STYLES:
            for w, h, target in ((0, 240, (0.5, 0.5)), (320, -1, (0.5, 0.5)), (320, 240, None),
                                 (320, 240, ("a", "b")), ("x", 240, (0.5, 0.5))):
                spy = SpyPainter(painter)
                stimulus.draw(spy, w, h, style, (0.2, 0.3), target, 0.5, 0, 9)
                self.assertEqual(spy.calls, ["save", "restore"], (w, h, target))
        painter.end()
        self.assertTrue(np.array_equal(_rgb(image), np.tile([0x34, 0x46, 0x56], (32, 32, 1))))

        # tiny and large screens plus odd coordinates render without errors
        for w, h in ((1, 1), (7, 5), (48, 32), (320, 240), (2560, 1440)):
            for style in stimulus.STYLES:
                for progress in (0.0, 0.5, 1.0):
                    image = _frame(style, (-0.4, 0.2), (1.6, 1.2), progress, 0, 1, w, h)
                    self.assertEqual((image.width(), image.height()), (w, h))
                    if w >= 48:
                        rgb = _rgb(image)
                        x, y = stimulus.ball_position(w, h, (-0.4, 0.2), (1.6, 1.2), progress, style)
                        if progress < 1.0:
                            self.assertGreater(_luma_map(rgb)[round(y), round(x)], BG_LUMA + 60, (style, w, h))
                        self.assertGreater(int(np.abs(rgb - np.array([0x34, 0x46, 0x56])).max()), 40, (style, w, h))


if __name__ == "__main__":
    unittest.main()
