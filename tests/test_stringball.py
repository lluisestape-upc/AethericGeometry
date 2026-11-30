"""Unit tests for the line-ball physics and drawing gesture."""
import math
import random

import pytest

from aetheric.stringball import (
    Ball, BallGameConfig, EndpointGrabber, SpawnDragger, StringBallGame,
    StringDrawer, StringEraser, segment_intersection,
)
from aetheric.tuning import (
    nearest_scale_freq, note_to_hz, scale_steps,
)


def _game(**overrides):
    cfg = BallGameConfig(spawn_jitter=0.0, **overrides)
    game = StringBallGame(cfg, rng=random.Random(0))
    game.reset(1280, 720)
    return game


class TestScaleHelpers:
    def test_note_to_hz(self):
        assert note_to_hz("A4") == pytest.approx(440.0)
        assert note_to_hz("C4") == pytest.approx(261.6255653, rel=1e-6)
        assert note_to_hz("A#3") == pytest.approx(note_to_hz("Bb3"))

    def test_nearest_scale_freq_stays_on_the_scale(self):
        root = note_to_hz("A3")
        steps = scale_steps("pentatonic_major")
        for freq in (110.0, 180.0, 260.0, 500.0, 900.0):
            note = nearest_scale_freq(freq, root, steps)
            semis = round(12.0 * math.log2(note / root))
            assert semis % 12 in steps


class TestStrings:
    def test_pitch_follows_height(self):
        game = _game()
        low = game.add_string((300, 600), (900, 600), 1280, 720)
        high = game.add_string((300, 200), (900, 200), 1280, 720)
        assert low is not None and high is not None
        assert high.freq > low.freq
        assert 0 <= high.pitch_class < 12
        assert high.note

    def test_short_strokes_are_ignored(self):
        game = _game(min_length=70.0)
        assert game.add_string((100, 100), (120, 100), 1280, 720) is None

    def test_oldest_string_is_dropped_at_the_limit(self):
        game = _game(max_strings=2)
        first = game.add_string((100, 100), (400, 100), 1280, 720)
        game.add_string((100, 200), (400, 200), 1280, 720)
        game.add_string((100, 300), (400, 300), 1280, 720)
        assert len(game.strings) == 2
        assert first not in game.strings


class TestEndpointEditing:
    def test_moving_an_endpoint_changes_length_and_pitch(self):
        game = _game()
        string = game.add_string((300, 600), (900, 600), 1280, 720)
        before = string.freq
        game.move_endpoint(string.uid, "b", 360, 600, 1280, 720)
        assert string.freq > before          # shorter string = higher
        assert string.note

    def test_moving_both_ends_down_lowers_pitch(self):
        game = _game()
        string = game.add_string((300, 400), (900, 400), 1280, 720)
        before = string.freq
        game.move_endpoint(string.uid, "a", 300, 700, 1280, 720)
        game.move_endpoint(string.uid, "b", 900, 700, 1280, 720)
        assert string.freq < before

    def test_endpoints_are_clamped(self):
        game = _game()
        string = game.add_string((300, 400), (900, 400), 1280, 720)
        game.move_endpoint(string.uid, "a", -100, 9999, 1280, 720)
        assert string.a == (0.0, 720.0)

    def test_nearest_endpoint(self):
        game = _game()
        string = game.add_string((300, 400), (900, 400), 1280, 720)
        assert game.nearest_endpoint(310, 410, 40) == (string, "a")
        assert game.nearest_endpoint(890, 390, 40) == (string, "b")
        assert game.nearest_endpoint(600, 400, 40) is None


class TestPluck:
    def test_crossing_a_string_plucks_it(self):
        game = _game()
        string = game.add_string((300, 400), (900, 400), 1280, 720)
        events = game.pluck_path((600, 300), (600, 500), speed=400)
        assert len(events) == 1
        assert events[0].uid == string.uid
        assert string.flash > 0.0
        assert game.sparks
        assert game.score == 1

    def test_slow_or_missing_crossing_does_not_pluck(self):
        game = _game()
        game.add_string((300, 400), (900, 400), 1280, 720)
        assert game.pluck_path((600, 300), (600, 500), speed=50) == []
        assert game.pluck_path((600, 300), (600, 350), speed=400) == []

    def test_brushing_close_to_a_string_plucks(self):
        game = _game(pluck_radius=18.0)
        string = game.add_string((300, 400), (900, 400), 1280, 720)
        events = game.pluck_path((600, 380), (600, 390), speed=300)
        assert len(events) == 1
        assert events[0].uid == string.uid

    def test_pluck_cooldown(self):
        game = _game()
        game.add_string((300, 400), (900, 400), 1280, 720)
        assert len(game.pluck_path((600, 300), (600, 500), 400)) == 1
        assert game.pluck_path((600, 500), (600, 300), 400) == []

    def test_sparks_expire(self):
        game = _game()
        game.enter_mode(False, 1280, 720)       # S mode: update still ages sparks
        game.add_string((300, 400), (900, 400), 1280, 720)
        game.pluck_path((600, 300), (600, 500), 400)
        assert game.sparks
        for _ in range(40):
            game.update(1.0 / 30.0, 1280, 720)
        assert game.sparks == []


class TestModes:
    def test_entering_s_mode_keeps_strings_and_removes_balls(self):
        game = _game()
        string = game.add_string((300, 400), (900, 400), 1280, 720)
        game.enter_mode(False, 1280, 720)
        assert string in game.strings
        assert game.balls == []
        assert game.balls_enabled is False

    def test_entering_b_mode_spawns_and_keeps_strings(self):
        game = _game()
        string = game.add_string((300, 400), (900, 400), 1280, 720)
        game.enter_mode(False, 1280, 720)
        game.enter_mode(True, 1280, 720)
        assert string in game.strings
        assert len(game.balls) == 1

    def test_s_mode_time_advances_for_cooldowns(self):
        game = _game()
        game.enter_mode(False, 1280, 720)
        before = game.time
        game.update(1.0 / 30.0, 1280, 720)
        assert game.time > before
        assert game.balls == []

    def test_s_mode_accepts_new_strings(self):
        game = _game()
        game.enter_mode(False, 1280, 720)
        string = game.add_string((300, 400), (900, 400), 1280, 720)
        assert string in game.strings
        assert game.balls == []
        assert game.remove_nearest(310, 410, 40) is string


class TestEndpointGrabber:
    def test_grabs_and_holds_one_endpoint(self):
        game = _game()
        string = game.add_string((300, 400), (900, 400), 1280, 720)
        grabber = EndpointGrabber(grab_radius=50, close_below=0.60,
                                  open_above=0.90)
        assert grabber.update((310, 410), 0.40, game) == (string.uid, "a")
        assert grabber.grab == (string.uid, "a")
        assert grabber.update((200, 200), 0.40, game) == (string.uid, "a")
        assert grabber.update((200, 200), 1.00, game) is None
        assert grabber.grab is None

    def test_allow_grab_false_does_not_start(self):
        game = _game()
        string = game.add_string((300, 400), (900, 400), 1280, 720)
        grabber = EndpointGrabber(grab_radius=50)
        assert grabber.update((310, 410), 0.40, game, allow_grab=False) is None
        assert grabber.grab is None


class TestSegmentIntersection:
    def test_crossing_segments(self):
        point = segment_intersection((0, 0), (10, 10), (0, 10), (10, 0))
        assert point == pytest.approx((5.0, 5.0))

    def test_non_crossing(self):
        assert segment_intersection((0, 0), (1, 1), (5, 5), (6, 6)) is None


class TestPhysics:
    def test_collision_plays_a_note_and_bounces(self):
        game = _game()
        string = game.add_string((300, 400), (900, 400), 1280, 720)
        game.balls = [Ball(x=600, y=380, vx=0.0, vy=300.0, radius=10.0)]

        for _ in range(20):
            game._step(1.0 / 240.0)

        assert game.events, "ball should have hit the string"
        event = game.events[0]
        assert event.uid == string.uid
        assert event.velocity > 0.0
        assert game.balls[0].vy < 0.0      # reflected upwards
        assert game.score >= 1
        assert game.combo >= 1
        assert game.balls[0].pitch_class == string.pitch_class
        assert string.flash > 0.0
        assert game.sparks

    def test_same_string_has_a_cooldown(self):
        game = _game(hit_cooldown=0.08)
        game.add_string((300, 400), (900, 400), 1280, 720)
        game.balls = [Ball(x=600, y=380, vx=0.0, vy=300.0, radius=10.0)]
        for _ in range(20):
            game._step(1.0 / 240.0)
        count = len(game.events)
        assert count >= 1

        game.balls = [Ball(x=600, y=380, vx=0.0, vy=300.0, radius=10.0)]
        for _ in range(5):
            game._step(1.0 / 240.0)
        assert len(game.events) == count

    def test_miss_removes_the_ball_and_resets_combo_when_empty(self):
        game = _game()
        game.combo = 5
        game.balls[0].y = 720 + 200
        game.update(1.0 / 30.0, 1280, 720)
        assert game.misses == 1
        assert game.combo == 0
        assert game.balls == []

    def test_losing_one_ball_keeps_the_combo_alive(self):
        game = _game()
        game.balls = [Ball(y=720 + 200), Ball(y=100)]
        game.combo = 5
        game.update(1.0 / 30.0, 1280, 720)
        assert game.misses == 1
        assert game.combo == 5
        assert len(game.balls) == 1


class TestSpawning:
    def test_new_balls_drop_periodically(self):
        game = _game(spawn_interval=0.5, max_balls=5)
        assert len(game.balls) == 1
        for _ in range(32):                     # just over 0.5 s at 60 fps
            game.update(1.0 / 60.0, 1280, 720)
        assert len(game.balls) >= 2

    def test_ball_count_is_capped(self):
        game = _game(spawn_interval=0.1, max_balls=2)
        for _ in range(120):
            game.update(1.0 / 60.0, 1280, 720)
        assert len(game.balls) <= 2

    def test_drop_point_moves_the_spawn(self):
        game = _game()
        game.set_spawn(300, 200, 1280, 720)
        game.balls.clear()
        game._spawn_ball()
        ball = game.balls[0]
        assert ball.x == pytest.approx(300, abs=1)
        assert ball.y == pytest.approx(200, abs=1)

    def test_drop_point_is_clamped_to_the_frame(self):
        game = _game()
        game.set_spawn(-100, 9999, 1280, 720)
        assert game.spawn_point[0] == game.cfg.ball_radius
        assert game.spawn_point[1] == 720 - game.cfg.ball_radius

    def test_speed_is_adjustable_and_clamped(self):
        game = _game(fall_speed=0.75)
        assert game.fall_speed == pytest.approx(0.75)
        game.adjust_speed(-10)
        assert game.fall_speed == pytest.approx(0.25)
        game.adjust_speed(10)
        assert game.fall_speed == pytest.approx(2.0)

    def test_lower_speed_falls_less_in_the_same_time(self):
        slow = _game(fall_speed=0.5)
        fast = _game(fall_speed=1.0)
        for game in (slow, fast):
            game.balls = [Ball(x=600, y=100, vx=0.0, vy=0.0, radius=10.0)]
            game._step(1.0 / 60.0)
        assert slow.balls[0].y < fast.balls[0].y


class TestSpawnDragger:
    def test_grabs_only_near_the_marker_and_drags_until_release(self):
        dragger = SpawnDragger(grab_radius=50, close_below=0.55,
                               open_above=0.85)
        assert dragger.update((500, 500), 0.40, (100, 100)) == (False, None)
        assert dragger.dragging is False

        dragging, point = dragger.update((100, 120), 0.40, (100, 100))
        assert dragging is True
        assert point == (100, 120)
        assert dragger.dragging is True

        dragging, point = dragger.update((250, 300), 0.40, (100, 100))
        assert dragging is True
        assert point == (250, 300)

        assert dragger.update((250, 300), 1.00, (100, 100)) == (False, None)
        assert dragger.dragging is False


class TestRemoval:
    def test_remove_nearest_deletes_only_that_string(self):
        game = _game()
        first = game.add_string((100, 200), (500, 200), 1280, 720)
        second = game.add_string((100, 500), (500, 500), 1280, 720)
        removed = game.remove_nearest(300, 210, 40.0)
        assert removed is first
        assert first not in game.strings
        assert second in game.strings

    def test_nothing_is_removed_outside_the_radius(self):
        game = _game()
        game.add_string((100, 200), (500, 200), 1280, 720)
        assert game.remove_nearest(900, 600, 40.0) is None
        assert len(game.strings) == 1

    def test_nearest_returns_a_line_within_radius(self):
        game = _game()
        string = game.add_string((100, 200), (500, 200), 1280, 720)
        assert game.nearest(300, 230, 40.0) is string
        assert game.nearest(300, 260, 40.0) is None


class TestStringEraser:
    def test_deletes_on_release_not_on_pinch_down(self):
        eraser = StringEraser(close_below=0.70, open_above=1.00)
        assert eraser.update(0.40) is False    # pinch starts, no delete yet
        assert eraser.pinching is True
        assert eraser.update(0.40) is False    # held: still no delete
        assert eraser.update(1.20) is True     # released: delete
        assert eraser.pinching is False

    def test_hysteresis_while_closed(self):
        eraser = StringEraser(close_below=0.70, open_above=1.00)
        eraser.update(0.40)
        assert eraser.update(0.90) is False    # between: stays armed
        assert eraser.pinching is True

    def test_release_without_a_pinch_does_nothing(self):
        eraser = StringEraser(close_below=0.70, open_above=1.00)
        assert eraser.update(1.20) is False

    def test_lost_hand_resets_without_deleting(self):
        eraser = StringEraser()
        eraser.update(0.40)
        assert eraser.update(None) is False
        assert eraser.pinching is False


class TestStringDrawer:
    def test_pinch_drag_release_commits_a_line(self):
        drawer = StringDrawer(close_below=0.60, open_above=0.90,
                              min_length=50.0)
        assert drawer.update((100, 100), 0.40) is None
        assert drawer.drawing is True
        assert drawer.update((300, 100), 0.40) is None
        assert drawer.preview == ((100, 100), (300, 100))

        committed = drawer.update((300, 100), 1.00)
        assert committed == ((100, 100), (300, 100))
        assert drawer.drawing is False

    def test_release_uses_the_last_pinched_point(self):
        drawer = StringDrawer(close_below=0.60, open_above=0.90,
                              min_length=50.0)
        drawer.update((100, 100), 0.40)
        drawer.update((300, 100), 0.40)
        # The hand opens at a different place; the line must end where the
        # preview showed it, not at the open-hand fingertip.
        committed = drawer.update((500, 500), 1.00)
        assert committed == ((100, 100), (300, 100))

    def test_short_stroke_is_discarded(self):
        drawer = StringDrawer(close_below=0.60, open_above=0.90,
                              min_length=50.0)
        drawer.update((100, 100), 0.40)
        drawer.update((110, 100), 0.40)
        assert drawer.update((110, 100), 1.00) is None

    def test_hand_loss_commits_after_three_frames(self):
        drawer = StringDrawer(close_below=0.60, open_above=0.90,
                              min_length=50.0)
        drawer.update((100, 100), 0.40)
        drawer.update((300, 100), 0.40)
        assert drawer.update(None, None) is None
        assert drawer.update(None, None) is None
        assert drawer.update(None, None) == ((100, 100), (300, 100))
        assert drawer.drawing is False
