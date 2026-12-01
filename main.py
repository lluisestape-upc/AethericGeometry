"""Gestural-Harmonic-Mapping — main event loop."""
import logging
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp

# Trigger mediapipe's lazy solution loader immediately after import.
# This must happen before any other custom-module imports; deferring it
# (e.g. inside a function) can cause AttributeError on some mediapipe builds.
try:
    _mp_hands = mp.solutions.hands
    _mp_draw  = mp.solutions.drawing_utils
except AttributeError:
    print(
        "ERROR: mediapipe.solutions is not available.\n"
        "Make sure you are using the project venv:\n"
        "  .\\venv\\Scripts\\activate\n"
        "  python main.py"
    )
    raise SystemExit(1)

from aetheric.config import (
    PINCH_THRESH, DOUBLE_PINCH_THRESH, PYRAMID_THRESH,
    COOLDOWN_FRAMES,
    MP_MIN_DETECTION, MP_MIN_TRACKING, MP_MAX_HANDS,
    CAMERA_INDEX, AMPLITUDE_HILO, AMPLITUDE_POLYGON,
    DISPLAY_WIDTH, DISPLAY_HEIGHT,
)
from aetheric.gestures import (
    lm_px, dist, mid, ALL_TIPS,
    THUMB, INDEX, MIDDLE, RING, PINKY,
    assign_hands, build_polygon_points,
)
from aetheric.renderer import (
    draw_skeleton, draw_hilo, draw_polygon,
    draw_note_label, draw_status_bar, draw_hints, draw_fps,
    draw_cooldown_border, draw_pinch_guides, draw_recording_indicator,
    draw_hold_panel, draw_voice_badge, draw_stringball,
    STATE_COLOR, NEAR_WHITE,
)
from aetheric.audio_map import compute_poly_sound
from aetheric.stringball import (
    BallGameConfig, StringBallGame, StringDrawer, StringEraser, SpawnDragger,
    EndpointGrabber,
)
from aetheric.synth import (
    SynthEngine, EFFECT_ORDER, quantize_pentatonic, pitch_from_norm, freq_to_note,
)
from aetheric.pluck import PLUCK_MODELS
import aetheric.knob as knobmod
from aetheric.knob import EffectKnobController, KnobPoseDetector, measure_hand
from aetheric.voice import VoiceListener
from aetheric.midiout import MidiController
from aetheric.config import (
    STRINGBALL_GRAVITY, STRINGBALL_RESTITUTION, STRINGBALL_BALL_RADIUS,
    STRINGBALL_MAX_STRINGS, STRINGBALL_MIN_LENGTH, STRINGBALL_ROOT_NOTE,
    STRINGBALL_SCALE, STRINGBALL_LO_HZ, STRINGBALL_HI_HZ,
    STRINGBALL_HIT_COOLDOWN, STRINGBALL_MIN_IMPACT, STRINGBALL_PLUCK_MIN_SPEED,
    STRINGBALL_PLUCK_RADIUS, STRINGBALL_ENDPOINT_GRAB_RADIUS,
    STRINGBALL_SPAWN_X,
    STRINGBALL_SPAWN_Y, STRINGBALL_SPAWN_JITTER, STRINGBALL_SPAWN_INTERVAL,
    STRINGBALL_MAX_BALLS, STRINGBALL_FALL_SPEED, STRINGBALL_SPAWN_GRAB_RADIUS,
    STRINGBALL_PLUCK_DECAY, STRINGBALL_PLUCK_BRIGHTNESS,
    STRINGBALL_PLUCK_MODEL,
    STRINGBALL_MAX_VOICES, STRINGBALL_DRAW_CLOSE, STRINGBALL_DRAW_OPEN,
    STRINGBALL_ERASE_CLOSE, STRINGBALL_ERASE_OPEN, STRINGBALL_ERASE_RADIUS,
    STRINGBALL_SUBSTEP, STRINGBALL_MAX_SUBSTEPS,
    KNOB_TURNS_FULL_RANGE, KNOB_DEAD_ZONE, KNOB_PINCH_CLOSE, KNOB_PINCH_OPEN,
    KNOB_EXTENDED_ABOVE, KNOB_FOLDED_BELOW, KNOB_REQUIRE_EXTENDED,
    VOICE_ENABLED, VOICE_MODELS, VOICE_DEVICE, VOICE_SAMPLE_RATE,
    VOICE_MIN_CONF, VOICE_PHRASE_CONF, VOICE_WAKE_CONF, VOICE_MIN_LEVEL,
    VOICE_WAKE_WORD, VOICE_WAKE_TIMEOUT, VOICE_SHORT_WORDS,
    MIDI_ENABLED, MIDI_OUT_PORT, MIDI_CHANNEL, MIDI_RATE_HZ, MIDI_SEND_NOTES,
    MIDI_CONTROLS,
)

# ── Logging — file, plus console when there is one ────────────────────────────
# A windowed PyInstaller build has no stdout: sys.stdout is None, and handing
# that to StreamHandler crashes on the first log line, before anything has had
# a chance to say why. The file handler is the one that matters in a frozen
# build, and it goes next to the executable rather than the working directory,
# which is wherever the user happened to double-click from.
def _log_path() -> Path:
    base = (Path(sys.executable).parent if getattr(sys, "frozen", False)
            else Path(__file__).parent)
    return base / "aetheric.log"


_handlers: list[logging.Handler] = [
    logging.FileHandler(_log_path(), encoding="utf-8")
]
if sys.stdout is not None:
    _handlers.append(logging.StreamHandler(sys.stdout))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=_handlers,
)
log = logging.getLogger(__name__)

WAVES = ("SIN", "SAW", "SQUARE", "TRIANGLE")

# Landmarks the rotary knob needs; kept small so building the map is cheap.
_KNOB_LANDMARKS = (
    knobmod.WRIST, knobmod.THUMB_TIP, knobmod.INDEX_MCP, knobmod.INDEX_TIP,
    knobmod.MIDDLE_MCP, knobmod.MIDDLE_TIP, knobmod.RING_TIP,
    knobmod.PINKY_MCP, knobmod.PINKY_TIP,
)

# Number keys select an effect directly, and z/x/c/v pick a waveform: keyboard
# mirrors of the voice commands. Everything the voice can do, the keyboard can
# do, so a missing microphone never costs a feature.
_EFFECT_KEYS = {str(i + 1): name for i, name in enumerate(EFFECT_ORDER)}
_WAVE_KEYS = dict(zip("zxcv", WAVES))


def _landmark_map(hand, W: int, H: int) -> dict:
    return {lid: lm_px(hand, lid, W, H) for lid in _KNOB_LANDMARKS}


# ── Initialisation helpers ────────────────────────────────────────────────────
def _init_camera(index: int) -> cv2.VideoCapture:
    cam = cv2.VideoCapture(index)
    if cam.isOpened():
        return cam
    for fallback in range(3):
        if fallback == index:
            continue
        cam = cv2.VideoCapture(fallback)
        if cam.isOpened():
            log.warning("Camera %d unavailable — using camera %d.", index, fallback)
            return cam
    log.error("No camera found. Connect a webcam and restart.")
    sys.exit(1)


def _fit_to_display(frame):
    """Resample the camera frame to the display size *before* anything is drawn.

    This is what keeps the HUD sharp. The camera here delivers 1920x1080 and
    many webcams refuse to negotiate anything else, so a window smaller than
    that used to leave OpenCV rescaling the *finished* frame — HUD text and all
    — with bilinear interpolation. Downsampling rendered text by an arbitrary
    ratio is exactly the operation that makes it look chewed, and no amount of
    better typography survives it.

    Resizing first, with INTER_AREA (a proper area average, the right filter
    for minification), means every glyph is rasterised once at final size and
    never resampled again. It also shrinks the MediaPipe input, which is free
    speed.
    """
    h, w = frame.shape[:2]
    if (w, h) == (DISPLAY_WIDTH, DISPLAY_HEIGHT):
        return frame
    interp = cv2.INTER_AREA if w > DISPLAY_WIDTH else cv2.INTER_LINEAR
    return cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT), interpolation=interp)


def _init_mediapipe():
    try:
        return _mp_hands.Hands(
            min_detection_confidence=MP_MIN_DETECTION,
            min_tracking_confidence=MP_MIN_TRACKING,
            max_num_hands=MP_MAX_HANDS,
        )
    except Exception as exc:
        log.error("Failed to initialise MediaPipe Hands: %s", exc)
        sys.exit(1)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    log.info("Starting Aetheric Geometry")
    hands_model = _init_mediapipe()
    cam         = _init_camera(CAMERA_INDEX)
    pluck_model = (STRINGBALL_PLUCK_MODEL
                   if STRINGBALL_PLUCK_MODEL in PLUCK_MODELS else "xylophone")
    synth       = SynthEngine(pluck_voices=STRINGBALL_MAX_VOICES,
                              pluck_model=pluck_model)
    if not synth.start():
        log.warning("Audio unavailable — running visual-only.")

    # ── Application state ─────────────────────────────────────────────────────
    state        = "IDLE"
    string_mode  = False
    ball_enabled = False
    waveform     = "SIN"
    active_l     = [INDEX]
    active_r     = [INDEX]
    prev_dpinch  = False
    pending      = None
    missing      = 0
    current_note = ""
    current_fx: dict = {}
    string_last_note = ""

    # FPS counter
    fps_count   = 0
    fps_display = 0
    fps_t       = time.time()

    # UI toggles
    mirrored   = True
    fullscreen = False
    recording  = False
    rec_count  = 0

    # ── Hold + rotary effect knob ─────────────────────────────────────────────
    fx_ctl = EffectKnobController(
        synth, EFFECT_ORDER,
        turns_for_full_range=KNOB_TURNS_FULL_RANGE,
        dead_zone_radians=KNOB_DEAD_ZONE,
    )
    knob_dets = {
        "R": KnobPoseDetector(KNOB_PINCH_CLOSE, KNOB_PINCH_OPEN,
                              KNOB_REQUIRE_EXTENDED, KNOB_EXTENDED_ABOVE,
                              KNOB_FOLDED_BELOW),
        "L": KnobPoseDetector(KNOB_PINCH_CLOSE, KNOB_PINCH_OPEN,
                              KNOB_REQUIRE_EXTENDED, KNOB_EXTENDED_ABOVE,
                              KNOB_FOLDED_BELOW),
    }
    knob_angle = None
    knob_gripping = False

    # ── String-ball game (B) ─────────────────────────────────────────────────
    string_game = StringBallGame(BallGameConfig(
        gravity=STRINGBALL_GRAVITY, restitution=STRINGBALL_RESTITUTION,
        ball_radius=STRINGBALL_BALL_RADIUS, max_strings=STRINGBALL_MAX_STRINGS,
        min_length=STRINGBALL_MIN_LENGTH, root_note=STRINGBALL_ROOT_NOTE,
        scale=STRINGBALL_SCALE, lo_hz=STRINGBALL_LO_HZ, hi_hz=STRINGBALL_HI_HZ,
        hit_cooldown=STRINGBALL_HIT_COOLDOWN,
        min_impact=STRINGBALL_MIN_IMPACT,
        pluck_min_speed=STRINGBALL_PLUCK_MIN_SPEED,
        pluck_radius=STRINGBALL_PLUCK_RADIUS,
        spawn_x=STRINGBALL_SPAWN_X,
        spawn_y=STRINGBALL_SPAWN_Y, spawn_jitter=STRINGBALL_SPAWN_JITTER,
        spawn_interval=STRINGBALL_SPAWN_INTERVAL,
        max_balls=STRINGBALL_MAX_BALLS, fall_speed=STRINGBALL_FALL_SPEED,
        spawn_grab_radius=STRINGBALL_SPAWN_GRAB_RADIUS,
        pluck_decay=STRINGBALL_PLUCK_DECAY, substep=STRINGBALL_SUBSTEP,
        max_substeps=STRINGBALL_MAX_SUBSTEPS,
    ))
    # One drawer per hand: in B both hands draw (and can draw at once), while
    # S keeps using the right hand for drawing and the left for erasing.
    string_drawers = {
        tag: StringDrawer(
            close_below=STRINGBALL_DRAW_CLOSE,
            open_above=STRINGBALL_DRAW_OPEN,
            min_length=STRINGBALL_MIN_LENGTH,
        )
        for tag in ("R", "L")
    }
    string_eraser = StringEraser(
        close_below=STRINGBALL_ERASE_CLOSE, open_above=STRINGBALL_ERASE_OPEN,
    )
    string_dragger = SpawnDragger(
        grab_radius=STRINGBALL_SPAWN_GRAB_RADIUS,
        close_below=STRINGBALL_ERASE_CLOSE, open_above=STRINGBALL_ERASE_OPEN,
    )
    endpoint_grabbers = {
        "R": EndpointGrabber(STRINGBALL_ENDPOINT_GRAB_RADIUS,
                             STRINGBALL_DRAW_CLOSE, STRINGBALL_DRAW_OPEN),
        "L": EndpointGrabber(STRINGBALL_ENDPOINT_GRAB_RADIUS,
                             STRINGBALL_DRAW_CLOSE, STRINGBALL_DRAW_OPEN),
    }
    prev_tips = {"R": None, "L": None}
    last_frame_t = time.time()

    def reset_string_session() -> None:
        """Common state reset when entering/switching/leaving S or B."""
        nonlocal state, prev_dpinch, pending, missing, active_l, active_r
        nonlocal current_note, current_fx, string_last_note, last_frame_t
        state        = "IDLE"
        prev_dpinch  = False
        pending      = None
        missing      = 0
        active_l     = [INDEX]
        active_r     = [INDEX]
        current_note = ""
        current_fx   = {}
        string_last_note = ""
        for drawer in string_drawers.values():
            drawer.cancel()
        string_eraser.reset()
        string_dragger.reset()
        for grabber in endpoint_grabbers.values():
            grabber.reset()
        for tag in prev_tips:
            prev_tips[tag] = None
        synth.release_hold()
        synth.clear_plucks()
        for det in knob_dets.values():
            det.reset()
        fx_ctl.release()
        last_frame_t = time.time()

    listener = VoiceListener(VOICE_MODELS, VOICE_SAMPLE_RATE, VOICE_DEVICE,
                             VOICE_ENABLED, VOICE_MIN_CONF, VOICE_PHRASE_CONF,
                             VOICE_WAKE_CONF, VOICE_MIN_LEVEL,
                             VOICE_WAKE_WORD, VOICE_WAKE_TIMEOUT,
                             VOICE_SHORT_WORDS)
    listener.start()

    midi = MidiController(MIDI_ENABLED, MIDI_OUT_PORT, MIDI_CHANNEL,
                          MIDI_RATE_HZ, MIDI_SEND_NOTES, MIDI_CONTROLS)

    def apply_command(cmd: str) -> None:
        """Route a command from either voice or keyboard."""
        nonlocal waveform
        if cmd.startswith("wave:"):
            # Takes effect on the next block whether or not anything is
            # sounding, so a shape can be auditioned through all four shapes
            # without letting go of it.
            waveform = cmd.split(":", 1)[1]
            synth.set_waveform(waveform)
            log.info("Waveform -> %s", waveform)
        elif cmd == "hold":
            if string_mode:
                log.info("Hold is unavailable in string-ball mode.")
            elif not synth.hold():
                log.info("Nothing sounding to hold.")
        elif cmd == "release":
            synth.release_hold()
            for det in knob_dets.values():
                det.reset()
            fx_ctl.release()
        elif cmd == "reset":
            for name in EFFECT_ORDER:
                synth.set_effect(name, 0.0)
            synth.set_effect("filter", 1.0)
            fx_ctl.select(fx_ctl.selected)
        elif cmd.startswith("select:"):
            fx_ctl.select(cmd.split(":", 1)[1])
        elif cmd.startswith("cycle:"):
            fx_ctl.cycle(int(cmd.split(":", 1)[1]))
        elif cmd.startswith("nudge:"):
            # voice.py resolves the direction and any spoken percentage into a
            # concrete delta before it gets here.
            value = fx_ctl.nudge(float(cmd.split(":", 1)[1]))
            log.info("%s -> %.0f%%", fx_ctl.selected, value * 100)

    # Opened at exactly the render size: any other size makes the window scale
    # the finished frame and undoes the work _fit_to_display just did.
    cv2.namedWindow("Aetheric Geometry", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Aetheric Geometry", DISPLAY_WIDTH, DISPLAY_HEIGHT)
    log.info("Keys: q=quit  f=fullscreen  m=mirror  r=record/stop  "
             "h=hold  g=release  tab=next effect  1-7=pick effect  "
             "z/x/c/v=sine/saw/square/triangle  s=string play  "
             "b=string ball  x=delete nearest string (string modes)")
    log.info("Voice: %s", listener.status)
    log.info("MIDI:  %s", midi.status)

    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                log.error("Failed to read camera frame — exiting.")
                break

            frame = _fit_to_display(frame)
            if mirrored:
                frame = cv2.flip(frame, 1)

            H, W    = frame.shape[:2]
            results = hands_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            # FPS counter
            fps_count += 1
            now = time.time()
            if now - fps_t >= 1.0:
                fps_display = fps_count
                fps_count   = 0
                fps_t       = now

            lh, rh = assign_hands(results)

            # ── Voice commands ────────────────────────────────────────────────
            for cmd in listener.poll():
                apply_command(cmd)

            frame_dt = max(0.0, min(0.1, now - last_frame_t))
            last_frame_t = now

            # ── Shared string board: S performance / B ball game ──────────────
            string_events = []
            string_hover = None
            string_erase_point = None
            grabbed = {}
            hand_data = {}
            pointer_tag = None
            if string_mode:
                synth.set_params(False, [], waveform)

                # One measurement per hand, shared by grab / draw / pluck.
                for tag, hand in (("R", rh), ("L", lh)):
                    if hand is None:
                        hand_data[tag] = None
                        endpoint_grabbers[tag].reset()
                        continue
                    point = mid(lm_px(hand, THUMB, W, H),
                                lm_px(hand, INDEX, W, H))
                    tip = lm_px(hand, INDEX, W, H)
                    pinch = measure_hand(_landmark_map(hand, W, H))["pinch"]
                    hand_data[tag] = (point, tip, pinch)

                # Pinching the crosshair drags the drop point (B only).
                spawn_consumed = False
                if ball_enabled:
                    pointer = rh or lh
                    if pointer is not None:
                        pointer_tag = "R" if pointer is rh else "L"
                        point, _, pinch = hand_data[pointer_tag]
                        was_dragging = string_dragger.dragging
                        dragging, new_spawn = string_dragger.update(
                            point, pinch, string_game.spawn_point)
                        if dragging:
                            if not was_dragging:
                                for drawer in string_drawers.values():
                                    drawer.cancel()
                                string_eraser.reset()
                            if new_spawn is not None:
                                string_game.set_spawn(
                                    new_spawn[0], new_spawn[1], W, H)
                            spawn_consumed = True
                        elif was_dragging:
                            # Release frame: do not also start drawing/erasing.
                            spawn_consumed = True
                    else:
                        string_dragger.reset()
                else:
                    string_dragger.reset()

                # Each hand may hold one endpoint, so both ends can stretch.
                for tag in ("R", "L"):
                    data = hand_data[tag]
                    grabber = endpoint_grabbers[tag]
                    if data is None:
                        grabber.reset()
                        continue
                    point, _, pinch = data
                    allow = not (spawn_consumed and pointer_tag == tag)
                    if string_drawers[tag].drawing:
                        allow = False
                    if (not ball_enabled and tag == "L"
                            and string_eraser.pinching):
                        allow = False
                    grab = grabber.update(point, pinch, string_game,
                                          allow_grab=allow)
                    if grab is not None:
                        string_game.move_endpoint(
                            grab[0], grab[1], point[0], point[1], W, H)
                        grabbed[tag] = grab

                # Endpoint grabbing has already claimed any hand that started
                # on an endpoint. In B both hands are drawing hands, each with
                # its own stroke; deletion there is the X key. S keeps the
                # right-draw / left-erase split.
                draw_tags: list[str] = []
                erase_tag = None
                if not spawn_consumed:
                    if ball_enabled:
                        draw_tags = [tag for tag in ("R", "L")
                                     if hand_data[tag] is not None
                                     and tag not in grabbed]
                    elif rh is not None and lh is not None:
                        if "R" not in grabbed:
                            draw_tags = ["R"]
                        if ("L" not in grabbed
                                and not string_drawers["L"].drawing):
                            erase_tag = "L"
                        elif "L" not in grabbed:
                            # Finish a left-hand stroke that started before
                            # the second hand appeared; do not switch roles
                            # in the middle of it.
                            draw_tags.append("L")
                    elif rh is not None or lh is not None:
                        tag = "R" if rh is not None else "L"
                        if tag not in grabbed:
                            drawer = string_drawers[tag]
                            probe_pinch = hand_data[tag][2]
                            probe_point = hand_data[tag][0]
                            probe_hover = string_game.nearest(
                                probe_point[0], probe_point[1],
                                STRINGBALL_ERASE_RADIUS)
                            if drawer.drawing:
                                draw_tags = [tag]
                            elif string_eraser.pinching:
                                erase_tag = tag
                            elif (probe_hover is not None
                                  and probe_pinch < STRINGBALL_ERASE_CLOSE):
                                erase_tag = tag
                            else:
                                draw_tags = [tag]

                # Advance every drawer, including idle ones: a hand that left
                # gets None so its stroke commits after the grace frames.
                for tag in ("R", "L"):
                    drawer = string_drawers[tag]
                    if tag in draw_tags:
                        _, tip, pinch = hand_data[tag]
                        committed = drawer.update(tip, pinch)
                        if committed is not None:
                            string_game.add_string(
                                committed[0], committed[1], W, H)
                    else:
                        drawer.update(None, None)

                if erase_tag is not None:
                    erase_point, _, erase_pinch = hand_data[erase_tag]
                    string_erase_point = erase_point
                    string_hover = string_game.nearest(
                        erase_point[0], erase_point[1],
                        STRINGBALL_ERASE_RADIUS)
                    if string_eraser.update(erase_pinch):
                        removed = string_game.remove_nearest(
                            erase_point[0], erase_point[1],
                            STRINGBALL_ERASE_RADIUS)
                        if removed is not None:
                            log.info("Removed string %s", removed.note)
                        string_hover = None
                else:
                    string_eraser.reset()

                string_events = string_game.update(frame_dt, W, H)

                # Hand plucks: an open fingertip crossing a string.
                hand_events = []
                for tag, data in hand_data.items():
                    if data is None:
                        prev_tips[tag] = None
                        continue
                    _, tip, pinch = data
                    prev = prev_tips[tag]
                    busy = (tag in grabbed
                            or string_drawers[tag].drawing
                            or (not ball_enabled and tag == "L"
                                and string_eraser.pinching)
                            or (spawn_consumed and pointer_tag == tag))
                    if not busy and prev is not None:
                        speed = dist(prev, tip) / max(frame_dt, 1e-3)
                        if speed >= STRINGBALL_PLUCK_MIN_SPEED:
                            hand_events.extend(
                                string_game.pluck_path(prev, tip, speed))
                    prev_tips[tag] = tip

                string_events.extend(hand_events)
                for event in string_events:
                    synth.pluck(event.freq, event.velocity,
                                STRINGBALL_PLUCK_DECAY,
                                brightness=STRINGBALL_PLUCK_BRIGHTNESS)

            # ── Held sound: hands drive the effect knob, not the note ─────────
            held = synth.is_held and not string_mode
            knob_gripping = False
            knob_angle = None
            if held:
                for tag, hand in (("R", rh), ("L", lh)):
                    det = knob_dets[tag]
                    if hand is None:
                        det.reset()
                        continue
                    m = measure_hand(_landmark_map(hand, W, H))
                    if det.push(m["pinch"], m["extensions"]):
                        fx_ctl.update(m["angle"], True)
                        knob_gripping = True
                        knob_angle = m["angle"]
                        break
                if not knob_gripping:
                    fx_ctl.release()

            # ── Two-hand gesture + state machine ──────────────────────────────
            poly_pts: list = []

            if not string_mode and lh and rh:
                missing = 0

                pl = lm_px(lh, THUMB, W, H);  il = lm_px(lh, INDEX, W, H)
                pr = lm_px(rh, THUMB, W, H);  ir = lm_px(rh, INDEX, W, H)

                pinch_l = dist(pl, il) < PINCH_THRESH
                pinch_r = dist(pr, ir) < PINCH_THRESH
                d_pinch = pinch_l and pinch_r
                rise    = d_pinch and not prev_dpinch
                fall    = not d_pinch and prev_dpinch
                kiss    = d_pinch and dist(mid(pl, il), mid(pr, ir)) < DOUBLE_PINCH_THRESH
                pyramid = (
                    sum(
                        1 for lid in ALL_TIPS
                        if dist(lm_px(lh, lid, W, H), lm_px(rh, lid, W, H)) < PYRAMID_THRESH
                    ) >= 4
                )

                if state == "IDLE":
                    if rise:
                        state   = "HILO"
                        pending = None
                        log.debug("IDLE → HILO")

                elif state == "HILO":
                    if kiss:
                        state    = "POLIGONO"
                        active_l = [INDEX]
                        active_r = [INDEX]
                        pending  = None
                        log.debug("HILO → POLIGONO (kiss)")
                    elif pyramid:
                        state    = "POLIGONO"
                        active_l = list(ALL_TIPS[1:])
                        active_r = list(ALL_TIPS[1:])
                        pending  = None
                        log.debug("HILO → POLIGONO (pyramid)")
                    elif rise:
                        pending = "RESET"
                    elif fall and pending == "RESET":
                        state    = "IDLE"
                        active_l = [INDEX]
                        active_r = [INDEX]
                        pending  = None
                        log.debug("HILO → IDLE")

                elif state == "POLIGONO":
                    if kiss:
                        state = "HILO"
                        log.debug("POLIGONO → HILO")
                    for lid in (MIDDLE, RING, PINKY):
                        if dist(pl, lm_px(lh, lid, W, H)) < PINCH_THRESH and lid not in active_l:
                            active_l.append(lid)
                        if dist(pr, lm_px(rh, lid, W, H)) < PINCH_THRESH and lid not in active_r:
                            active_r.append(lid)

                prev_dpinch = d_pinch

                if state == "POLIGONO":
                    poly_pts = build_polygon_points(lh, rh, active_l, active_r, W, H)

            elif not string_mode and state != "IDLE":
                missing += 1
                if missing > COOLDOWN_FRAMES:
                    log.debug("Hands lost — reset to IDLE")
                    state       = "IDLE"
                    prev_dpinch = False
                    active_l    = [INDEX]
                    active_r    = [INDEX]
                    synth.send_midi_note(None)

            # ── Sound ─────────────────────────────────────────────────────────
            note_pos = None
            current_freq = None

            if string_mode:
                if string_events:
                    event = string_events[-1]
                    string_last_note = event.note
                    current_note = event.note
                    current_freq = event.freq
                    note_pos     = event.point
                else:
                    current_note = string_last_note
                current_fx = {}

            elif held:
                # The note is frozen and the hands are on the knob, so the
                # gesture-to-pitch path is deliberately dormant.
                pass

            elif state == "IDLE":
                synth.set_params(False, [], waveform)
                current_note = ""
                current_fx   = {}

            elif state == "HILO" and lh and rh:
                il_pos = lm_px(lh, INDEX, W, H)
                ir_pos = lm_px(rh, INDEX, W, H)
                freq   = quantize_pentatonic(
                    pitch_from_norm(dist(il_pos, ir_pos) / W, lo=880.0, hi=110.0)
                )
                synth.set_params(True, [freq], waveform, amplitude=AMPLITUDE_HILO)
                current_freq = freq
                new_note = freq_to_note(freq)
                if new_note != current_note:
                    synth.send_midi_note(freq)
                current_note = new_note
                current_fx   = {}
                note_pos     = mid(il_pos, ir_pos)

            elif state == "POLIGONO" and poly_pts:
                freqs, effects, note_pos = compute_poly_sound(
                    poly_pts, active_l, active_r, W, H
                )
                synth.set_params(True, freqs, waveform,
                                 amplitude=AMPLITUDE_POLYGON, effects=effects)
                current_freq = freqs[0]
                new_note = freq_to_note(freqs[0])
                if new_note != current_note:
                    synth.send_midi_note(freqs[0])
                current_note = new_note
                current_fx   = effects

            # ── MIDI mirror ───────────────────────────────────────────────────
            # Sent every frame, but MidiController drops anything that has not
            # actually changed, so a still hand produces no traffic.
            if midi.available:
                midi.send_effects(synth.snapshot_effects())
                if string_mode:
                    # Plucks are polyphonic; the monophonic MIDI mirror would
                    # only capture the last note, so leave it silent for now.
                    midi.send_pitch(None)
                elif held:
                    pass                      # frozen note keeps sounding
                elif state == "IDLE":
                    midi.send_pitch(None)
                elif current_freq:
                    midi.send_pitch(current_freq)

            # ── Render ────────────────────────────────────────────────────────
            draw_skeleton(frame, results)
            if string_mode:
                display_state = "STRINGBALL" if ball_enabled else "STRINGPLAY"
            else:
                display_state = state
            col = STATE_COLOR.get(display_state, NEAR_WHITE)

            if string_mode:
                previews = [drawer.preview
                            for drawer in string_drawers.values()
                            if drawer.preview is not None]
                draw_stringball(
                    frame, string_game, previews, W, H,
                    hover_uid=(string_hover.uid if string_hover else None),
                    erase_point=string_erase_point,
                    erase_radius=STRINGBALL_ERASE_RADIUS,
                    erasing=string_eraser.pinching,
                    spawn_dragging=string_dragger.dragging,
                    grabbed_endpoints=set(grabbed.values()),
                    pluck_model=pluck_model,
                )
            else:
                if state == "IDLE":
                    h = lh or rh
                    if h:
                        draw_pinch_guides(frame, h, W, H)

                if state == "HILO" and lh and rh:
                    draw_hilo(frame, lh, rh, W, H, col)
                elif state == "POLIGONO":
                    draw_polygon(frame, poly_pts, col)

            if note_pos:
                draw_note_label(frame, current_note, note_pos[0], note_pos[1], col)

            if not string_mode and state != "IDLE" and missing > 0:
                draw_cooldown_border(frame, missing, W, H)

            draw_status_bar(frame, display_state, waveform, len(poly_pts),
                            current_note, current_fx, W, H)
            draw_hints(frame, display_state, recording)
            draw_fps(frame, fps_display, W)
            if listener.available:
                draw_voice_badge(frame, listener.wake_word, listener.awake, W, H)

            if held:
                draw_hold_panel(frame, synth.snapshot_effects(), EFFECT_ORDER,
                                fx_ctl.selected, knob_gripping, knob_angle, W, H)

            if recording:
                draw_recording_indicator(frame, W)

            cv2.imshow("Aetheric Geometry", frame)

            # ── Key handling ──────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("f"):
                fullscreen = not fullscreen
                prop = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty("Aetheric Geometry", cv2.WND_PROP_FULLSCREEN, prop)
                log.info("Fullscreen %s", "on" if fullscreen else "off")
            elif key == ord("m"):
                mirrored = not mirrored
                log.info("Mirror %s", "on" if mirrored else "off")
            elif key == ord("n"):
                index = (PLUCK_MODELS.index(pluck_model) + 1) % len(PLUCK_MODELS)
                pluck_model = PLUCK_MODELS[index]
                synth.set_pluck_model(pluck_model)
                log.info("Instrument → %s", pluck_model)
            elif key == ord("s"):
                if string_mode and not ball_enabled:
                    string_mode = False
                    ball_enabled = False
                    string_game.clear_strings()
                    string_game.balls.clear()
                    string_game.sparks.clear()
                    reset_string_session()
                    synth.set_params(False, [], waveform)
                    synth.send_midi_note(None)
                    if midi.available:
                        midi.send_pitch(None)
                    log.info("STRING PLAY OFF")
                else:
                    string_mode = True
                    ball_enabled = False
                    string_game.enter_mode(False, W, H)
                    reset_string_session()
                    synth.set_params(False, [], waveform)
                    log.info("STRING PLAY ON — right pinch draws; left "
                             "erases; open hand plucks; pinch endpoint to stretch")
            elif key == ord("b"):
                if string_mode and ball_enabled:
                    string_mode = False
                    ball_enabled = False
                    string_game.clear_strings()
                    string_game.balls.clear()
                    string_game.sparks.clear()
                    reset_string_session()
                    synth.set_params(False, [], waveform)
                    synth.send_midi_note(None)
                    if midi.available:
                        midi.send_pitch(None)
                    log.info("STRING BALL OFF")
                else:
                    string_mode = True
                    ball_enabled = True
                    string_game.enter_mode(True, W, H)
                    reset_string_session()
                    synth.set_params(False, [], waveform)
                    log.info("STRING BALL ON — both hands draw; X deletes; "
                             "pinch crosshair to move drop; [ ] speed")
            elif key == ord("x") and string_mode:
                tips = [lm_px(hand, INDEX, W, H)
                        for hand in (rh, lh) if hand is not None]
                best = None
                for tip in tips:
                    string = string_game.nearest(
                        tip[0], tip[1], STRINGBALL_ERASE_RADIUS)
                    if string is None:
                        continue
                    distance = string.closest(tip[0], tip[1])[2]
                    if best is None or distance < best[0]:
                        best = (distance, tip)
                if not tips:
                    log.info("Point at a string to delete it.")
                elif best is None:
                    log.info("No string within reach.")
                else:
                    removed = string_game.remove_nearest(
                        best[1][0], best[1][1], STRINGBALL_ERASE_RADIUS)
                    if removed is not None:
                        log.info("Removed string %s", removed.note)
            elif key == ord("[") and string_mode and ball_enabled:
                speed = string_game.adjust_speed(-0.1)
                log.info("Fall speed %.2fx", speed)
            elif key == ord("]") and string_mode and ball_enabled:
                speed = string_game.adjust_speed(0.1)
                log.info("Fall speed %.2fx", speed)
            elif key == ord("r"):
                if not recording:
                    synth.start_recording()
                    recording = True
                else:
                    rec_count += 1
                    path = synth.stop_recording(f"recording_{rec_count:03d}.wav")
                    if path:
                        log.info("Saved: %s", path)
                    recording = False
            elif key == ord("h"):
                apply_command("hold")
            elif key == ord("g"):
                apply_command("release")
            elif key == 9:  # Tab
                apply_command("cycle:1")
            elif 32 <= key < 127 and chr(key) in _EFFECT_KEYS:
                apply_command(f"select:{_EFFECT_KEYS[chr(key)]}")
            elif 32 <= key < 127 and chr(key) in _WAVE_KEYS:
                apply_command(f"wave:{_WAVE_KEYS[chr(key)]}")

    finally:
        listener.stop()
        midi.close()
        if recording:
            synth.stop_recording(f"recording_{rec_count + 1:03d}.wav")
        synth.send_midi_note(None)
        synth.stop()
        cam.release()
        hands_model.close()
        cv2.destroyAllWindows()
        log.info("Shutdown complete")


if __name__ == "__main__":
    main()
