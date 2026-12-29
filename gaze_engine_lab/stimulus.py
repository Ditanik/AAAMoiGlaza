"""Optional visual themes for the full-screen fixation calibration.

The stage fills the background (#344656) and then calls::

    draw(p, w, h, style, previous, target, progress, index, total)

``p`` is an already active QPainter, ``previous`` and ``target`` are normalised
(x, y) pairs, ``progress`` runs from 0 to 1 and ``index`` is zero based among
``total`` points.  While ``progress`` < 1 the module draws the moving ball
itself: at progress 0 it sits exactly on ``previous``, at progress 1 its path
ends exactly on ``target``.  Progress 1 means "landed": no ball is drawn, only
static scenery remains, so the stage can paint its usual fixation dot and
progress ring on top.  Nothing here reads input, plays sound, draws text or
flashes: every frame depends only on the arguments.  Coordinates are clamped
to [0, 1]; ``previous=None`` starts the ball at ``target`` (an in-place hop).

Styles
------
``TRAIL``   a hopping luminous orb with a fading comet trail; after landing it
            leaves a soft halo, thin rings and a few sparkles around the point.
``BLOCKS``  an automatic arcade scene: a glossy ball flies along an arc and
            shatters the coloured block of the current fixation; an automatic
            platform glides along the bottom rail beneath it.
"""

from functools import lru_cache
from math import ceil, cos, hypot, isfinite, pi, sin

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QLinearGradient,
    QPainter,
    QPen,
    QPolygonF,
    QRadialGradient,
)

BACKGROUND = "#344656"
TRAIL = "trail"
BLOCKS = "blocks"
STYLES = (TRAIL, BLOCKS)
DEFAULT_STYLE = TRAIL

_ALIASES = {
    TRAIL: {"trail", "glow", "orb", "ball", "bounce", "comet", "firefly", "trail_ball", "glow_ball",
            "след", "хвост", "шарик", "прыгающий", "светящийся", "0"},
    BLOCKS: {"blocks", "block", "bricks", "brick", "breaker", "block_breaker", "arcade", "platform",
             "paddle", "блоки", "кирпичи", "платформа", "аркада", "1"},
}

# (core, mid, glow) for the orb; index cycles through the palettes.
_ORB_PALETTES = (
    ((255, 249, 234), (255, 209, 128), (255, 150, 74)),
    ((255, 242, 238), (255, 173, 158), (255, 102, 122)),
    ((240, 255, 251), (150, 240, 224), (52, 204, 192)),
    ((250, 244, 255), (207, 180, 255), (157, 118, 255)),
)
_GLOW_STOPS = ((0.0, 1.0), (0.38, 0.46), (0.72, 0.12), (1.0, 0.0))
_TRAIL_SPAN = 0.42
_TAIL_SAMPLES = 72
_TRAIL_SPARKLES = 6
_TRAIL_BOUNCES = ((0.0, 0.40, 1.0), (0.40, 0.72, 0.56), (0.72, 1.0, 0.28))

# (main, light) for the block, platform and ball of the fixation.
_BLOCK_PALETTE = (
    ((255, 125, 110), (255, 178, 153)),
    ((255, 182, 72), (255, 215, 138)),
    ((63, 214, 196), (146, 242, 226)),
    ((92, 184, 255), (166, 220, 255)),
    ((176, 139, 255), (215, 194, 255)),
    ((255, 133, 179), (255, 184, 211)),
)
_DONE_COLOR = (105, 231, 204)
_FRAGMENTS = 13
_DUST = 9
_BREAK_EARLIEST = 0.55


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def style_key(style):
    """Canonical style name; aliases and unknown values fall back to TRAIL."""
    if style is None:
        return DEFAULT_STYLE
    if isinstance(style, bool):
        return BLOCKS if style else TRAIL
    if isinstance(style, (int, float)):
        return BLOCKS if int(style) == 1 else TRAIL
    key = str(style).strip().lower()
    for name, aliases in _ALIASES.items():
        if key in aliases:
            return name
    return DEFAULT_STYLE


def ball_position(w, h, previous, target, progress, style=DEFAULT_STYLE):
    """Pixel (x, y) of the moving ball at ``progress``; exact at both ends."""
    w, h = _number(w, 0.0), _number(h, 0.0)
    target = _point(target, (0.5, 0.5))
    previous = _point(previous, target)
    u = _progress(progress)
    x0, y0 = previous[0] * w, previous[1] * h
    x1, y1 = target[0] * w, target[1] * h
    if w <= 0.0 or h <= 0.0:
        return _mix(x0, x1, _ease(u)), _mix(y0, y1, _ease(u))
    kind = style_key(style)
    return _flight(w, h, kind, x0, y0, x1, y1, _ball_radius(w, h))(u)


def draw(p, w, h, style, previous, target, progress, index=0, total=1):
    """Paint one frame on the active QPainter ``p``; keeps the painter state."""
    p.save()
    try:
        _draw(p, w, h, style, previous, target, progress, index, total)
    finally:
        p.restore()


# --------------------------------------------------------------------------- #
# Frame dispatcher
# --------------------------------------------------------------------------- #


def _draw(p, w, h, style, previous, target, progress, index, total):
    w, h = _number(w, 0.0), _number(h, 0.0)
    if not (isfinite(w) and isfinite(h)) or w <= 0.0 or h <= 0.0:
        return
    target = _point(target)
    if target is None:
        return
    previous = _point(previous, target)
    u = _progress(progress)
    index = _count(index, 0)
    total = _count(total, 1)
    radius = _ball_radius(w, h)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    if style_key(style) == BLOCKS:
        _draw_blocks(p, w, h, previous, target, u, radius, index, total)
    else:
        _draw_trail(p, w, h, previous, target, u, radius, index)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def _clamp(value, low, high):
    return low if value < low else high if value > high else value


def _mix(a, b, t):
    return a + (b - a) * t


def _mix_rgb(a, b, t):
    t = _clamp(t, 0.0, 1.0)
    return (
        int(round(a[0] + (b[0] - a[0]) * t)),
        int(round(a[1] + (b[1] - a[1]) * t)),
        int(round(a[2] + (b[2] - a[2]) * t)),
    )


def _rgba(rgb, alpha):
    return QColor(rgb[0], rgb[1], rgb[2], int(round(255.0 * _clamp(alpha, 0.0, 1.0))))


def _ease(t):
    """Quintic ease with zero velocity and acceleration at both ends."""
    t = _clamp(t, 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _number(value, fallback):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    return number if isfinite(number) else fallback


def _count(value, fallback):
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return fallback


def _progress(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if number != number else _clamp(number, 0.0, 1.0)


def _point(value, fallback=None):
    """Normalised pair clamped to the screen, or ``fallback`` when unusable."""
    try:
        x, y = float(value[0]), float(value[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return fallback
    if not (isfinite(x) and isfinite(y)):
        return fallback
    return _clamp(x, 0.0, 1.0), _clamp(y, 0.0, 1.0)


def _rand(seed):
    """Small stateless hash in [0, 1): keeps debris identical between frames."""
    z = (int(seed) + 0x9E3779B9) & 0xFFFFFFFF
    z = ((z ^ (z >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    z = ((z ^ (z >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    z ^= z >> 16
    return (z & 0xFFFFFFFF) / 4294967296.0


def _ball_radius(w, h):
    return _clamp(0.0135 * min(w, h), 8.0, 15.0)


# --------------------------------------------------------------------------- #
# Trajectory
# --------------------------------------------------------------------------- #


def _hops(u):
    """Three bounces of decreasing height on u in [0, 1], zero at both ends."""
    u = _clamp(u, 0.0, 1.0)
    for start, stop, height in _TRAIL_BOUNCES:
        if u <= stop or stop == 1.0:
            local = (u - start) / (stop - start)
            return height * 4.0 * local * (1.0 - local)
    return 0.0


def _hop_height(w, h, distance):
    base = _clamp(0.078 * min(w, h), 14.0, 76.0)
    return base * (0.72 + 0.28 * _clamp(distance / (0.42 * min(w, h)), 0.0, 1.0))


def _arc_height(w, h, distance):
    base = _clamp(0.068 * min(w, h), 12.0, 64.0)
    return base * (0.62 + 0.38 * _clamp(distance / (0.38 * min(w, h)), 0.0, 1.0))


def _room(w, h, x0, y0, x1, y1, radius, wanted):
    """Hop amplitude and direction (+1 down, -1 up) that stay on the screen."""
    safe_low, safe_high = radius + 4.0, h - radius - 4.0
    up = min(y0, y1) - safe_low
    down = safe_high - max(y0, y1)
    if up >= down:
        return max(0.0, min(wanted, up)), -1.0
    return max(0.0, min(wanted, down)), 1.0


def _flight(w, h, kind, x0, y0, x1, y1, radius):
    """Return ``at(u)``: the ball's pixel path, exactly (x0, y0) .. (x1, y1)."""
    distance = hypot(x1 - x0, y1 - y0)
    if kind == BLOCKS:
        amplitude, direction = _room(w, h, x0, y0, x1, y1, radius, _arc_height(w, h, distance))

        def at(u):
            eased = _ease(u)
            return (
                x0 + (x1 - x0) * eased,
                y0 + (y1 - y0) * eased + direction * amplitude * 4.0 * u * (1.0 - u),
            )

        return at
    amplitude, direction = _room(w, h, x0, y0, x1, y1, radius, _hop_height(w, h, distance))

    def at(u):
        eased = _ease(u)
        return (
            x0 + (x1 - x0) * eased,
            y0 + (y1 - y0) * eased + direction * amplitude * _hops(u),
        )

    return at


# --------------------------------------------------------------------------- #
# Low level painting
# --------------------------------------------------------------------------- #


def _soft_disc(p, x, y, radius, rgb, alpha, stops=_GLOW_STOPS):
    peak = _clamp(alpha, 0.0, 1.0)
    if radius <= 0.1 or peak <= 0.003:
        return
    gradient = QRadialGradient(QPointF(x, y), radius)
    for offset, share in stops:
        gradient.setColorAt(offset, _rgba(rgb, peak * share))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(gradient))
    p.drawEllipse(QPointF(x, y), radius, radius)


def _disc(p, x, y, radius, color):
    if radius <= 0.05:
        return
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(color)
    p.drawEllipse(QPointF(x, y), radius, radius)


def _sparkle(p, x, y, size, rgb, core):
    _soft_disc(p, x, y, size * 3.4, rgb, 0.34)
    waist = size * 0.38
    point = size * 2.1
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(_rgba(rgb, 0.72))
    p.drawPolygon(
        QPolygonF(
            [
                QPointF(x, y - point),
                QPointF(x + waist, y - waist),
                QPointF(x + point, y),
                QPointF(x + waist, y + waist),
                QPointF(x, y + point),
                QPointF(x - waist, y + waist),
                QPointF(x - point, y),
                QPointF(x - waist, y - waist),
            ]
        )
    )
    _disc(p, x, y, max(0.8, size * 0.42), _rgba(core, 0.92))


# --------------------------------------------------------------------------- #
# Style 1: hopping luminous orb with a fading trail
# --------------------------------------------------------------------------- #


def _draw_trail(p, w, h, previous, target, u, radius, index):
    core, mid, glow = _ORB_PALETTES[index % len(_ORB_PALETTES)]
    x0, y0 = previous[0] * w, previous[1] * h
    x1, y1 = target[0] * w, target[1] * h
    at = _flight(w, h, TRAIL, x0, y0, x1, y1, radius)
    if u >= 1.0:
        _trail_rest(p, w, h, x1, y1, radius, index, core, mid, glow)
        return
    _trail_comet(p, at, u, w, h, radius, mid, glow)
    _trail_orb(p, *at(u), radius, core, mid, glow)


def _trail_comet(p, at, u, w, h, radius, mid, glow):
    """Fading tail along the travelled path; its length follows the ball speed."""
    tail = max(0.0, u - _TRAIL_SPAN)
    points = [at(u)]
    for step in range(1, _TAIL_SAMPLES + 1):
        points.append(at(_mix(u, tail, step / _TAIL_SAMPLES)))
    lengths = [0.0]
    for a, b in zip(points, points[1:]):
        lengths.append(lengths[-1] + hypot(b[0] - a[0], b[1] - a[1]))
    length = min(lengths[-1], _clamp(0.40 * min(w, h), 110.0, 440.0))
    if length < 1.0:
        return
    count = int(_clamp(ceil(length / max(1.6, radius * 0.42)), 2, 90))
    settle = _clamp((u - 0.84) / 0.16, 0.0, 1.0)
    fade = 1.0 - settle * settle * (3.0 - 2.0 * settle)  # evaporates into the landing
    if fade <= 0.004:
        return
    last = len(points) - 1
    for j in range(count - 1, -1, -1):  # oldest first, the newest lies under the orb
        life = 1.0 - j / (count - 1)
        if life * fade <= 0.02:
            continue
        distance = length * (1.0 - life)
        while last > 0 and lengths[last] > distance:
            last -= 1
        if last == len(points) - 1:
            x, y = points[last]
        else:
            span = lengths[last + 1] - lengths[last]
            share = 0.0 if span <= 1e-9 else (distance - lengths[last]) / span
            x = _mix(points[last][0], points[last + 1][0], share)
            y = _mix(points[last][1], points[last + 1][1], share)
        tint = _mix_rgb(mid, glow, (1.0 - life) ** 1.1)
        width = radius * (0.46 + 0.98 * life ** 0.72)
        _soft_disc(p, x, y, width, tint, 0.50 * life ** 1.55 * fade)


def _trail_orb(p, x, y, radius, core, mid, glow):
    _soft_disc(p, x, y, radius * 4.6, glow, 0.32)
    _soft_disc(p, x, y, radius * 2.2, mid, 0.66)
    gradient = QRadialGradient(QPointF(x, y), radius * 1.42)
    gradient.setColorAt(0.0, _rgba(core, 1.0))
    gradient.setColorAt(0.52, _rgba(core, 0.98))
    gradient.setColorAt(0.78, _rgba(mid, 0.88))
    gradient.setColorAt(1.0, _rgba(mid, 0.0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(gradient))
    p.drawEllipse(QPointF(x, y), radius * 1.42, radius * 1.42)
    _disc(p, x - radius * 0.30, y - radius * 0.32, radius * 0.25, _rgba((255, 255, 255), 0.9))


def _trail_rest(p, w, h, x, y, radius, index, core, mid, glow):
    base = max(radius, 11.0)
    _soft_disc(p, x, y, base * 4.0, glow, 0.24)
    _soft_disc(p, x, y, base * 2.6, mid, 0.14)
    p.setBrush(Qt.BrushStyle.NoBrush)
    for scale, alpha, width in ((2.55, 0.50, 1.8), (3.35, 0.24, 1.3), (4.2, 0.10, 1.1)):
        p.setPen(QPen(_rgba(mid, alpha), width))
        p.drawEllipse(QPointF(x, y), base * scale, base * scale)
    for j in range(_TRAIL_SPARKLES):
        turn = _rand(index * 7919 + j * 104729 + 3)
        reach = _rand(index * 6007 + j * 15485863 + 11)
        size = _rand(index * 3571 + j * 32452843 + 17)
        angle = 2.0 * pi * (j + 0.15 + 0.7 * turn) / _TRAIL_SPARKLES
        rho = base * (3.75 + 1.05 * reach)
        sx, sy = x + cos(angle) * rho, y + sin(angle) * rho
        if 3.0 <= sx <= w - 3.0 and 3.0 <= sy <= h - 3.0:
            _sparkle(p, sx, sy, base * (0.15 + 0.12 * size), mid, core)


# --------------------------------------------------------------------------- #
# Style 2: ball shatters the block of the fixation, automatic platform
# --------------------------------------------------------------------------- #


def _accent(index):
    main, light = _BLOCK_PALETTE[index % len(_BLOCK_PALETTE)]
    return main, light, _mix_rgb(main, (16, 26, 42), 0.52)


def _block_half(w, h):
    return 0.5 * _clamp(0.105 * min(w, h), 44.0, 96.0)


def _block_center(x, y, w, h, half):
    low_x, high_x = half + 4.0, w - half - 4.0
    low_y, high_y = half + 4.0, h - half - 4.0
    cx = w / 2.0 if low_x > high_x else _clamp(x, low_x, high_x)
    cy = h / 2.0 if low_y > high_y else _clamp(y, low_y, high_y)
    return cx, cy


def _platform_metrics(w, h):
    width = _clamp(0.19 * w, 92.0, 250.0)
    height = _clamp(0.018 * h, 10.0, 18.0)
    y = h - _clamp(0.056 * h, 37.0, 52.0)
    return width, height, y


def _draw_blocks(p, w, h, previous, target, u, radius, index, total):
    main, light, dark = _accent(index)
    palette = (main, light, dark)
    x0, y0 = previous[0] * w, previous[1] * h
    x1, y1 = target[0] * w, target[1] * h
    half = _block_half(w, h)
    at = _flight(w, h, BLOCKS, x0, y0, x1, y1, radius)

    _rail(p, w, h, index, total, light)
    _platform(p, w, h, _mix(x0, x1, _ease(u)), palette)
    cx, cy = _block_center(x1, y1, w, h, half)
    if index > 0:
        old_x, old_y = _block_center(x0, y0, w, h, half)
        if hypot(old_x - cx, old_y - cy) > half * 0.6:  # a repeated point has one spot
            _shards(p, old_x, old_y, w, h, half, index - 1, _accent(index - 1), 1.0, 0.68)

    if u >= 1.0:
        _shards(p, cx, cy, w, h, half, index, palette, 1.0, 1.0)
    else:
        broken_at = _break_point(at, x1, y1, half)
        if u < broken_at:
            _intact_block(p, cx, cy, half * 2.0, palette)
        else:
            _burst(p, cx, cy, w, h, half, index, palette, (u - broken_at) / (1.0 - broken_at))
        _block_ball(p, at, u, radius, palette)


def _break_point(at, tx, ty, half):
    """First progress at which the ball reaches the face of the block."""
    touch = half * 0.85
    if hypot(at(0.0)[0] - tx, at(0.0)[1] - ty) <= touch:
        return _BREAK_EARLIEST
    low, high = 0.0, 1.0
    for _ in range(24):
        mid = 0.5 * (low + high)
        x, y = at(mid)
        if hypot(x - tx, y - ty) <= touch:
            high = mid
        else:
            low = mid
    return max(_BREAK_EARLIEST, high)


def _intact_block(p, cx, cy, side, palette):
    main, light, dark = palette
    half = side / 2.0
    corner = side * 0.21
    _soft_disc(p, cx, cy, side * 1.08, main, 0.25)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(_rgba((8, 14, 24), 0.38))
    p.drawRoundedRect(QRectF(cx - half, cy - half + side * 0.075, side, side), corner, corner)
    body = QLinearGradient(cx - half, cy - half, cx + half, cy + half)
    body.setColorAt(0.0, _rgba(_mix_rgb(light, (255, 255, 255), 0.25), 1.0))
    body.setColorAt(0.42, _rgba(main, 1.0))
    body.setColorAt(1.0, _rgba(_mix_rgb(main, (12, 22, 38), 0.42), 1.0))
    p.setPen(QPen(_rgba(_mix_rgb(main, (8, 16, 28), 0.55), 0.9), max(1.2, side * 0.02)))
    p.setBrush(QBrush(body))
    p.drawRoundedRect(QRectF(cx - half, cy - half, side, side), corner, corner)

    gloss = QRectF(cx - half * 0.70, cy - half * 0.74, side * 0.60, side * 0.19)
    shine = QLinearGradient(0.0, gloss.top(), 0.0, gloss.bottom())
    shine.setColorAt(0.0, _rgba((255, 255, 255), 0.40))
    shine.setColorAt(1.0, _rgba((255, 255, 255), 0.06))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(shine))
    p.drawRoundedRect(gloss, side * 0.095, side * 0.095)

    inset = side * 0.17
    inner = QRectF(cx - half + inset, cy - half + inset, side - 2.0 * inset, side - 2.0 * inset)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(_rgba((255, 255, 255), 0.22), max(1.2, side * 0.024)))
    p.drawRoundedRect(inner, side * 0.11, side * 0.11)

    gem = side * 0.105
    diamond = QPolygonF(
        [
            QPointF(cx, cy - gem * 1.25),
            QPointF(cx + gem, cy),
            QPointF(cx, cy + gem * 1.25),
            QPointF(cx - gem, cy),
        ]
    )
    p.setPen(QPen(_rgba((255, 255, 255), 0.42), max(1.2, side * 0.024)))
    p.setBrush(_rgba((255, 255, 255), 0.13))
    p.drawPolygon(diamond)
    _disc(p, cx, cy, gem * 0.34, _rgba((255, 255, 255), 0.72))


def _burst(p, cx, cy, w, h, half, index, palette, q):
    main, light, _dark = palette
    q = _clamp(q, 0.0, 1.0)
    _soft_disc(p, cx, cy, half * (1.7 + 0.9 * q), main, 0.34 * (1.0 - q) ** 2)
    eased = 1.0 - (1.0 - q) ** 3
    ring = half * (0.82 + 1.35 * eased)
    ring_alpha = 0.46 * (1.0 - q) ** 1.6
    if ring_alpha > 0.004:
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_rgba(light, ring_alpha), max(1.1, half * 0.075 * (1.0 - 0.55 * q))))
        p.drawEllipse(QPointF(cx, cy), ring, ring)
    _shards(p, cx, cy, w, h, half, index, palette, q, 1.0)
    _dust(p, cx, cy, w, h, half, index, palette, q)


@lru_cache(maxsize=64)
def _shard_specs(index):
    return tuple(
        tuple(_rand(index * 401 + j * 97 + k * 7919 + 13) for k in range(11))
        for j in range(_FRAGMENTS)
    )


def _shards(p, cx, cy, w, h, half, index, palette, q, settled):
    main, light, dark = palette
    q = _clamp(q, 0.0, 1.0)
    eased = 1.0 - (1.0 - q) ** 3
    alpha = (0.94 - 0.10 * q) * settled
    for j, r in enumerate(_shard_specs(index)):
        angle = 2.0 * pi * (j + 0.85 * (r[0] - 0.5)) / _FRAGMENTS
        distance = half * (0.08 + 0.42 * r[1]) + half * (0.86 + 0.76 * r[2]) * eased
        size = half * (0.20 + 0.28 * r[3])
        spin = (r[4] - 0.5) * 2.0 * (1.3 + 1.4 * r[5])
        rotation = 2.0 * pi * r[6] + spin * eased
        sag = half * (0.12 + 0.30 * r[7])
        sides = 3 if r[8] < 0.42 else 4
        if r[9] < 0.52:
            base = main
        elif r[9] < 0.80:
            base = light
        else:
            base = dark
        tint = _mix_rgb(base, light if r[10] < 0.5 else dark, 0.18 * r[10])
        px = cx + cos(angle) * distance
        py = cy + sin(angle) * distance + sag * q * q
        margin = size * 1.25 + 2.0  # a vertex may reach 1.2 * size from the centre
        px = _clamp(px, margin, max(margin, w - margin))
        py = _clamp(py, margin, max(margin, h - margin))
        points = []
        for k in range(sides):
            vertex = rotation + 2.0 * pi * k / sides + (r[(k + 1) % 11] - 0.5) * 0.7
            reach = size * (0.68 + 0.52 * r[(k + 3) % 11])
            points.append(QPointF(px + cos(vertex) * reach, py + sin(vertex) * reach))
        p.setPen(QPen(_rgba(_mix_rgb(tint, dark, 0.45), alpha * 0.85), max(1.0, size * 0.10)))
        p.setBrush(_rgba(tint, alpha))
        p.drawPolygon(QPolygonF(points))


@lru_cache(maxsize=64)
def _dust_specs(index):
    return tuple(
        tuple(_rand(index * 733 + j * 59 + k * 6151 + 29) for k in range(7))
        for j in range(_DUST)
    )


def _dust(p, cx, cy, w, h, half, index, palette, q):
    main, light, _dark = palette
    if q >= 0.999:
        return
    eased = 1.0 - (1.0 - q) ** 2.4
    for r in _dust_specs(index):
        angle = 2.0 * pi * r[0]
        distance = half * (0.10 + 0.40 * r[1]) + half * (1.15 + 0.95 * r[2]) * eased
        size = half * (0.055 + 0.060 * r[3])
        px = cx + cos(angle) * distance
        py = cy + sin(angle) * distance + half * 0.35 * q * q
        px = _clamp(px, 4.0, max(4.0, w - 4.0))
        py = _clamp(py, 4.0, max(4.0, h - 4.0))
        alpha = 0.85 * (1.0 - q) ** 1.7 * (0.55 + 0.45 * r[4])
        rgb = light if r[5] < 0.5 else main
        _soft_disc(p, px, py, size * 2.3, rgb, alpha)
        _disc(p, px, py, size * 0.62, _rgba(light, alpha))


def _rail(p, w, h, index, total, light):
    _pw, _ph, y = _platform_metrics(w, h)
    margin = _clamp(0.035 * w, 16.0, 44.0)
    left, right = margin, w - margin
    if right <= left + 4.0:
        return
    pen = QPen(_rgba((255, 255, 255), 0.11), max(1.4, _ph * 0.12))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    p.drawLine(QPointF(left, y), QPointF(right, y))
    if total < 2 or total > 40 or (right - left) / total < 11.0:
        return
    step = (right - left) / total
    p.setPen(Qt.PenStyle.NoPen)
    for i in range(total):
        x = left + (i + 0.5) * step
        if i < index:
            _disc(p, x, y, 2.4, _rgba(_DONE_COLOR, 0.60))
        elif i == index:
            _disc(p, x, y, 3.4, _rgba(light, 0.95))
        else:
            _disc(p, x, y, 2.2, _rgba((255, 255, 255), 0.20))


def _platform(p, w, h, anchor, palette):
    main, light, dark = palette
    width, height, y = _platform_metrics(w, h)
    half = height / 2.0
    low, high = width / 2.0 + 6.0, w - width / 2.0 - 6.0
    cx = w / 2.0 if low > high else _clamp(anchor, low, high)
    _soft_disc(p, cx, y + half * 0.15, width * 0.50, main, 0.22)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(_rgba((6, 12, 22), 0.42))
    p.drawEllipse(QPointF(cx, y + half * 0.55), width * 0.47, half * 0.95)
    body = QLinearGradient(cx, y - half, cx, y + half)
    body.setColorAt(0.0, _rgba(_mix_rgb(light, (255, 255, 255), 0.35), 1.0))
    body.setColorAt(0.46, _rgba(main, 1.0))
    body.setColorAt(1.0, _rgba(dark, 1.0))
    p.setPen(QPen(_rgba(_mix_rgb(dark, (8, 14, 24), 0.35), 0.95), max(1.0, height * 0.09)))
    p.setBrush(QBrush(body))
    p.drawRoundedRect(QRectF(cx - width / 2.0, y - half, width, height), half, half)
    pen = QPen(_rgba((255, 255, 255), 0.55), max(1.0, height * 0.13))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    p.drawLine(
        QPointF(cx - width / 2.0 + height * 0.95, y - half * 0.36),
        QPointF(cx + width / 2.0 - height * 0.95, y - half * 0.36),
    )
    p.setPen(Qt.PenStyle.NoPen)
    for side in (-1.0, 1.0):
        _disc(
            p,
            cx + side * (width / 2.0 - half * 1.15),
            y + half * 0.02,
            half * 0.30,
            _rgba((255, 255, 255), 0.72),
        )


def _block_ball(p, at, u, radius, palette):
    main, light, dark = palette
    start = max(0.0, u - 0.12)
    for step in range(9, 0, -1):
        fade = step / 9.0
        life = 1.0 - fade
        x, y = at(_mix(u, start, fade))
        _soft_disc(p, x, y, radius * (0.55 + 0.75 * life), light, 0.24 * life ** 1.5)
    x, y = at(u)
    _soft_disc(p, x, y, radius * 3.1, main, 0.30)
    sphere = QRadialGradient(QPointF(x - radius * 0.32, y - radius * 0.36), radius * 1.55)
    sphere.setColorAt(0.0, _rgba((255, 255, 255), 1.0))
    sphere.setColorAt(0.30, _rgba(light, 1.0))
    sphere.setColorAt(0.72, _rgba(main, 1.0))
    sphere.setColorAt(1.0, _rgba(dark, 1.0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(sphere))
    p.drawEllipse(QPointF(x, y), radius, radius)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(_rgba(light, 0.40), max(1.0, radius * 0.10)))
    p.drawArc(QRectF(x - radius * 0.84, y - radius * 0.84, radius * 1.68, radius * 1.68), -150 * 16, 95 * 16)
    _disc(p, x - radius * 0.34, y - radius * 0.38, radius * 0.24, _rgba((255, 255, 255), 0.92))
