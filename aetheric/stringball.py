"""Line-ball game: hand-drawn strings, a falling ball, a note per hit.

This is the playable counterpart to the continuous instrument states.  The
player draws straight lines in the air; each line becomes a string whose pitch
comes from where it was drawn.  A ball falls from a fixed point, bounces off
the strings, and each first contact triggers that string's note.

Everything here is plain geometry and a fixed-step physics loop — no camera,
audio device or MediaPipe types — so collisions, note events and drawing
gestures are unit-tested without hardware.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .tuning import (
    freq_to_note, nearest_scale_freq, note_to_hz, pitch_from_norm, scale_steps,
)


@dataclass(frozen=True)
class NoteEvent:
    uid: int
    freq: float
    note: str
    velocity: float
    impact: float
    point: tuple[float, float]


@dataclass
class String:
    uid: int
    a: tuple[float, float]
    b: tuple[float, float]
    freq: float
    note: str
    pitch_class: int
    thickness: float = 3.5
    last_hit: float = -1e9

    @property
    def midpoint(self) -> tuple[float, float]:
        return ((self.a[0] + self.b[0]) * 0.5,
                (self.a[1] + self.b[1]) * 0.5)

    @property
    def length(self) -> float:
        return math.hypot(self.b[0] - self.a[0], self.b[1] - self.a[1])

    def closest(self, px: float, py: float) -> tuple[float, float, float]:
        """Closest point on the segment, plus its distance to ``p``."""
        ax, ay = self.a
        bx, by = self.b
        dx, dy = bx - ax, by - ay
        length_sq = dx * dx + dy * dy
        if length_sq <= 1e-9:
            return ax, ay, math.hypot(px - ax, py - ay)
        t = ((px - ax) * dx + (py - ay) * dy) / length_sq
        t = max(0.0, min(1.0, t))
        cx, cy = ax + t * dx, ay + t * dy
        return cx, cy, math.hypot(px - cx, py - cy)


@dataclass
class Ball:
    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    radius: float = 12.0
    trail: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class Ripple:
    x: float
    y: float
    note: str
    age: float = 0.0
    life: float = 0.55


@dataclass
class BallGameConfig:
    gravity: float = 1500.0
    restitution: float = 0.72
    ball_radius: float = 12.0
    max_strings: int = 12
    min_length: float = 70.0
    root_note: str = "A3"
    scale: str = "pentatonic_major"
    lo_hz: float = 130.81
    hi_hz: float = 1046.50
    hit_cooldown: float = 0.08
    min_impact: float = 80.0
    spawn_x: float = 0.5
    spawn_y: float = 0.08
    spawn_jitter: float = 0.0
    spawn_interval: float = 2.0
    max_balls: int = 5
    fall_speed: float = 0.75
    spawn_grab_radius: float = 60.0
    pluck_decay: float = 0.9
    substep: float = 1.0 / 240.0
    max_substeps: int = 12


class StringBallGame:
    """The board, ball, score and collision events."""

    def __init__(self, config: BallGameConfig | None = None, rng=None):
        self.cfg = config or BallGameConfig()
        self._steps = scale_steps(self.cfg.scale)
        self._root_hz = note_to_hz(self.cfg.root_note)
        self._rng = rng or random.Random()

        self.strings: list[String] = []
        self.balls: list[Ball] = []
        self.spawn_point: tuple[float, float] | None = None
        self.events: list[NoteEvent] = []
        self.ripples: list[Ripple] = []
        self.score = 0
        self.combo = 0
        self.best_combo = 0
        self.misses = 0
        self.time = 0.0
        self._fall_speed = max(0.25, min(2.0, float(self.cfg.fall_speed)))

        self._next_uid = 1
        self._accum = 0.0
        self._spawn_timer = 0.0
        self._W = 1280
        self._H = 720

    # ── Setup ────────────────────────────────────────────────────────────────
    def reset(self, W: int, H: int) -> None:
        self._W, self._H = int(W), int(H)
        self.strings.clear()
        self.balls.clear()
        self.events.clear()
        self.ripples.clear()
        self.score = 0
        self.combo = 0
        self.best_combo = 0
        self.misses = 0
        self.time = 0.0
        self._accum = 0.0
        self._spawn_timer = 0.0
        if self.spawn_point is None:
            self.spawn_point = (W * self.cfg.spawn_x, H * self.cfg.spawn_y)
        else:
            self.set_spawn(self.spawn_point[0], self.spawn_point[1], W, H)
        self._spawn_ball()

    def clear_strings(self) -> None:
        self.strings.clear()

    @property
    def fall_speed(self) -> float:
        return self._fall_speed

    def adjust_speed(self, delta: float) -> float:
        """Change the fall-speed multiplier, clamped to a playable range."""
        self._fall_speed = max(0.25, min(2.0, self._fall_speed + float(delta)))
        return self._fall_speed

    def set_spawn(self, x: float, y: float, W: int, H: int) -> None:
        self._W, self._H = int(W), int(H)
        r = self.cfg.ball_radius
        self.spawn_point = (
            max(r, min(W - r, float(x))),
            max(r, min(H - r, float(y))),
        )

    def _spawn_ball(self) -> None:
        if len(self.balls) >= self.cfg.max_balls:
            return
        W, H = self._W, self._H
        r = self.cfg.ball_radius
        jitter = self.cfg.spawn_jitter
        if self.spawn_point is None:
            self.spawn_point = (W * self.cfg.spawn_x, H * self.cfg.spawn_y)
        sx, sy = self.spawn_point
        self.balls.append(Ball(
            x=max(r, min(W - r, sx + self._rng.uniform(-jitter, jitter))),
            y=max(r, min(H - r, sy + self._rng.uniform(-jitter, jitter))),
            vx=self._rng.uniform(-jitter, jitter) * 0.5,
            vy=0.0,
            radius=r,
        ))

    # ── Strings ──────────────────────────────────────────────────────────────
    def add_string(self, a: tuple[float, float], b: tuple[float, float],
                   W: int, H: int) -> String | None:
        """Commit a drawn line as a string, or return None if it is too short."""
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if length < self.cfg.min_length:
            return None

        mid_y = (a[1] + b[1]) * 0.5
        norm = max(0.0, min(1.0, 1.0 - mid_y / max(H, 1)))
        freq = nearest_scale_freq(
            pitch_from_norm(norm, lo=self.cfg.lo_hz, hi=self.cfg.hi_hz),
            self._root_hz, self._steps)
        pitch_class = int(round(69 + 12.0 * math.log2(freq / 440.0))) % 12

        string = String(
            uid=self._next_uid, a=(float(a[0]), float(a[1])),
            b=(float(b[0]), float(b[1])), freq=freq,
            note=freq_to_note(freq), pitch_class=pitch_class,
        )
        self._next_uid += 1
        self.strings.append(string)
        if len(self.strings) > self.cfg.max_strings:
            self.strings.pop(0)
        return string

    def nearest(self, x: float, y: float, radius: float) -> String | None:
        """The closest string within ``radius`` pixels of a point."""
        best: String | None = None
        best_distance = float(radius)
        for string in self.strings:
            _, _, distance = string.closest(float(x), float(y))
            if distance <= best_distance:
                best = string
                best_distance = distance
        return best

    def remove_nearest(self, x: float, y: float, radius: float) -> String | None:
        """Delete one string near a point and return it, or None."""
        string = self.nearest(x, y, radius)
        if string is not None:
            self.strings.remove(string)
        return string

    # ── Simulation ───────────────────────────────────────────────────────────
    def update(self, dt: float, W: int, H: int) -> list[NoteEvent]:
        """Advance one video frame; spawn, simulate and expire balls."""
        self._W, self._H = int(W), int(H)
        if self.spawn_point is None:
            self.reset(W, H)

        self.events = []
        dt = max(0.0, min(0.1, float(dt)))

        interval = max(0.1, float(self.cfg.spawn_interval))
        self._spawn_timer += dt
        if (len(self.balls) < self.cfg.max_balls
                and self._spawn_timer >= interval):
            self._spawn_timer -= interval
            self._spawn_ball()
            if len(self.balls) >= self.cfg.max_balls:
                # Do not bank a burst of spawns while the cap is reached.
                self._spawn_timer = min(self._spawn_timer, interval)

        self._accum += dt
        steps = 0
        while self._accum >= self.cfg.substep and steps < self.cfg.max_substeps:
            self._step(self.cfg.substep)
            self._accum -= self.cfg.substep
            steps += 1

        for ripple in self.ripples:
            ripple.age += dt
        self.ripples = [r for r in self.ripples if r.age < r.life]

        for ball in list(self.balls):
            ball.trail.append((ball.x, ball.y))
            if len(ball.trail) > 18:
                ball.trail.pop(0)
            if ball.y > H + ball.radius * 3:
                self.balls.remove(ball)
                self.misses += 1
                if not self.balls:
                    self.combo = 0

        return list(self.events)

    def _step(self, dt: float) -> None:
        self.time += dt
        W, H = self._W, self._H
        gravity = self.cfg.gravity * self._fall_speed

        for ball in self.balls:
            ball.vy += gravity * dt
            ball.x += ball.vx * dt
            ball.y += ball.vy * dt

            r = ball.radius
            if ball.x < r:
                ball.x = r
                ball.vx = abs(ball.vx) * self.cfg.restitution
            elif ball.x > W - r:
                ball.x = W - r
                ball.vx = -abs(ball.vx) * self.cfg.restitution
            if ball.y < r:
                ball.y = r
                ball.vy = abs(ball.vy) * self.cfg.restitution

            for string in self.strings:
                cx, cy, distance = string.closest(ball.x, ball.y)
                clearance = r + string.thickness * 0.5
                if distance >= clearance:
                    continue

                if distance < 1e-6:
                    nx, ny = 0.0, -1.0
                else:
                    nx = (ball.x - cx) / distance
                    ny = (ball.y - cy) / distance

                # Separate first, then reflect only if moving into the string.
                ball.x = cx + nx * (clearance + 0.5)
                ball.y = cy + ny * (clearance + 0.5)
                vn = ball.vx * nx + ball.vy * ny
                if vn < 0.0:
                    ball.vx -= (1.0 + self.cfg.restitution) * vn * nx
                    ball.vy -= (1.0 + self.cfg.restitution) * vn * ny
                    ball.vx *= 0.995
                    ball.vy *= 0.995

                impact = abs(vn)
                if (impact >= self.cfg.min_impact
                        and self.time - string.last_hit >= self.cfg.hit_cooldown):
                    string.last_hit = self.time
                    velocity = max(0.25, min(1.0, impact / 900.0))
                    event = NoteEvent(
                        uid=string.uid, freq=string.freq, note=string.note,
                        velocity=velocity, impact=impact, point=(cx, cy),
                    )
                    self.events.append(event)
                    self.ripples.append(Ripple(cx, cy, string.note))
                    self.score += 1
                    self.combo += 1
                    self.best_combo = max(self.best_combo, self.combo)


class StringDrawer:
    """Pinch-drag-release gesture that produces one straight string.

    A stroke is only committed on release, so a wobbly hand cannot leave a
    trail of accidental strings.  The pinch has separate start/stop thresholds
    for the same reason the effect knob does: a hand resting on the boundary
    must not chatter.
    """

    def __init__(self, close_below: float = 0.55, open_above: float = 0.85,
                 min_length: float = 70.0):
        if open_above <= close_below:
            raise ValueError("open_above must exceed close_below")
        self._close = float(close_below)
        self._open = float(open_above)
        self._min_length = float(min_length)
        self._drawing = False
        self._start: tuple[float, float] | None = None
        self._last: tuple[float, float] | None = None
        self._missed = 0

    @property
    def drawing(self) -> bool:
        return self._drawing

    @property
    def preview(self) -> tuple[tuple[float, float], tuple[float, float]] | None:
        if self._drawing and self._start is not None and self._last is not None:
            return self._start, self._last
        return None

    def cancel(self) -> None:
        self._drawing = False
        self._start = None
        self._last = None
        self._missed = 0

    def _commit(self):
        start, end = self._start, self._last
        self.cancel()
        if start is None or end is None:
            return None
        if math.hypot(end[0] - start[0], end[1] - start[1]) < self._min_length:
            return None
        return start, end

    def update(self, tip: tuple[float, float] | None, pinch: float | None):
        """Feed one frame; return ``(a, b)`` when a stroke is committed.

        The endpoint is the last position seen while pinched, not the position
        of the open hand on the release frame — opening the fingers moves the
        index tip and would otherwise shorten or skew the line.

        A hand that disappears mid-stroke gets three frames of grace before the
        last valid stroke is committed.  MediaPipe occasionally drops a frame
        exactly when the hand starts to open, and cancel-on-first-miss made
        otherwise complete lines vanish.
        """
        if tip is None or pinch is None:
            if self._drawing:
                self._missed += 1
                if self._missed >= 3:
                    return self._commit()
            return None

        self._missed = 0
        x, y = float(tip[0]), float(tip[1])
        if not self._drawing:
            if pinch < self._close:
                self._drawing = True
                self._start = (x, y)
                self._last = (x, y)
            return None

        if pinch > self._open:
            return self._commit()

        self._last = (x, y)
        return None


class StringEraser:
    """Left-hand pinch that deletes the string under the pinch point.

    Deletion happens on **release**, not on pinch-down.  That matches the
    drawing gesture (pinch, drag, release) and gives the player a chance to
    see the highlighted target while the hand is closed.  Moving away before
    releasing cancels the deletion because the caller checks the release point.

    Holding the pinch closed never repeats: only the falling edge reports.
    """

    def __init__(self, close_below: float = 0.70, open_above: float = 1.00):
        if open_above <= close_below:
            raise ValueError("open_above must exceed close_below")
        self._close = float(close_below)
        self._open = float(open_above)
        self._pinching = False

    @property
    def pinching(self) -> bool:
        return self._pinching

    def reset(self) -> None:
        self._pinching = False

    def update(self, pinch: float | None) -> bool:
        """Return True on the frame the pinch is released."""
        if pinch is None:
            self.reset()
            return False
        if not self._pinching:
            if float(pinch) < self._close:
                self._pinching = True
            return False
        if float(pinch) > self._open:
            self._pinching = False
            return True
        return False


class SpawnDragger:
    """Pinch the drop-point crosshair and drag it anywhere on screen.

    A pinch only grabs the point when it starts within ``grab_radius`` of the
    marker, so ordinary drawing pinches never move the drop point.  The new
    point is reported every frame while held; release leaves it where it was.
    """

    def __init__(self, grab_radius: float = 60.0, close_below: float = 0.55,
                 open_above: float = 0.85):
        if open_above <= close_below:
            raise ValueError("open_above must exceed close_below")
        self._grab_radius = max(0.0, float(grab_radius))
        self._close = float(close_below)
        self._open = float(open_above)
        self._dragging = False

    @property
    def dragging(self) -> bool:
        return self._dragging

    def reset(self) -> None:
        self._dragging = False

    def update(self, point: tuple[float, float] | None,
               pinch: float | None,
               spawn: tuple[float, float] | None):
        """Return ``(dragging, new_spawn_point)`` for this frame."""
        if point is None or pinch is None or spawn is None:
            self.reset()
            return False, None

        if not self._dragging:
            distance = math.hypot(point[0] - spawn[0], point[1] - spawn[1])
            if pinch < self._close and distance <= self._grab_radius:
                self._dragging = True
                return True, point
            return False, None

        if pinch > self._open:
            self._dragging = False
            return False, None
        return True, point
