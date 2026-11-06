#!/usr/bin/env python3
"""Hand -> robot hand, in Python.

Watches your hand through the webcam and drives the Arduino robot hand from
~/hand-mirror. It sends exactly what the web app sends,

    H,<thumb>,<index>,<middle>,<ring>,<pinky>\\n      servo angles, 0..180

at 115200 baud to ~/hand-mirror/robot-hand/robot-hand.ino.

Run it from ~/hand-py:

    .venv/bin/python hand_robot.py                  preview only, no robot
    .venv/bin/python hand_robot.py --list           show serial ports
    .venv/bin/python hand_robot.py --port auto      find the Arduino and drive it

In the window: o = test open, f = test fist, q or Esc = quit.
Each finger's open/closed servo angle lives in calibration.json (made on first run).
"""

import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import serial
from mediapipe.tasks.python import BaseOptions, vision
from serial.tools import list_ports

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / 'hand_landmarker.task'
MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/hand_landmarker/'
             'hand_landmarker/float16/latest/hand_landmarker.task')
CAL_PATH = HERE / 'calibration.json'

BAUD = 115200            # must match BAUD in robot-hand.ino
SEND_S = 1 / 30          # at most ~30 updates a second; plenty for hobby servos
KEEPALIVE_S = 0.5        # resend now and then even when nothing changed
READY_WAIT_S = 4.0       # boards reset when the port opens; give the banner time
IDLE_S = 0.9             # hand gone this long -> relax open
TEST_S = 1.5             # how long the o / f test poses hold

NAMES = ['thumb', 'index', 'middle', 'ring', 'pinky']
FINGERS = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
# Same tuning as the web app: total bend over a finger's three knuckles, and
# how close the thumb tip gets to the pinky knuckle, in palm lengths.
FINGER_BEND_OPEN, FINGER_BEND_CLOSED = 25.0, 230.0
THUMB_REACH_OPEN, THUMB_REACH_CLOSED = 1.05, 0.45

# One-euro smoothing on the five curls: steady while still, quick while moving.
EURO_MIN_CUTOFF, EURO_BETA, EURO_D_CUTOFF = 1.5, 0.6, 1.0

CONNECTIONS = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]
WINDOW = 'Hand -> Robot'
FONT = cv2.FONT_HERSHEY_SIMPLEX
# BGR, matching the web app's palette.
TEAL, GREY, DIM, TEXT, BAD = (212, 234, 94), (150, 139, 139), (95, 86, 86), (238, 233, 233), (113, 113, 248)


# --- finger maths --------------------------------------------------------------

def clamp01(v):
    return 0.0 if v < 0 else 1.0 if v > 1 else v


def round_half_up(v):
    """Round like JavaScript's Math.round, so both apps send identical angles."""
    return int(math.floor(v + 0.5))


def _bend(a, b, c):
    """Angle at joint b between bones a->b and b->c, in degrees. 0 = straight."""
    u = [b[i] - a[i] for i in range(3)]
    v = [c[i] - b[i] for i in range(3)]
    n = math.hypot(*u) * math.hypot(*v)
    if n < 1e-12:
        return 0.0
    cos = sum(u[i] * v[i] for i in range(3)) / n
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def finger_curls(pts):
    """0 = straight .. 1 = fully curled, thumb first. pts: 21 (x, y, z) world landmarks."""
    palm = math.dist(pts[0], pts[9]) or 1.0
    reach = math.dist(pts[4], pts[17]) / palm
    curls = [clamp01((THUMB_REACH_OPEN - reach) / (THUMB_REACH_OPEN - THUMB_REACH_CLOSED))]
    for m, p, d, t in FINGERS[1:]:
        total = _bend(pts[0], pts[m], pts[p]) + _bend(pts[m], pts[p], pts[d]) + _bend(pts[p], pts[d], pts[t])
        curls.append(clamp01((total - FINGER_BEND_OPEN) / (FINGER_BEND_CLOSED - FINGER_BEND_OPEN)))
    return curls


def curls_to_angles(curls, cal):
    return [round_half_up(o + (c - o) * k) for k, (o, c) in zip(curls, cal)]


def protocol_line(angles):
    return 'H,' + ','.join(str(a) for a in angles) + '\n'


def _euro_alpha(dt, cutoff):
    tau = 1 / (2 * math.pi * cutoff)
    return 1 / (1 + tau / dt)


class OneEuro:
    def __init__(self):
        self.x = None
        self.dx = None
        self.t = None

    def reset(self):
        self.x = None

    def __call__(self, values, t):
        if self.x is None:
            self.x, self.dx, self.t = list(values), [0.0] * len(values), t
            return list(self.x)
        dt = max(1e-3, t - self.t)
        self.t = t
        ad = _euro_alpha(dt, EURO_D_CUTOFF)
        for i, v in enumerate(values):
            self.dx[i] += ad * ((v - self.x[i]) / dt - self.dx[i])
            a = _euro_alpha(dt, EURO_MIN_CUTOFF + EURO_BETA * abs(self.dx[i]))
            self.x[i] += a * (v - self.x[i])
        return list(self.x)


def pick_hand(handedness, source, last_label):
    """Index of the hand that drives the robot, or None.

    The frame is mirrored before detection, which is what MediaPipe's
    left/right labels assume -- so "Right" really is your right hand."""
    labels = [h[0].category_name for h in handedness]
    if source != 'any':
        want = source.capitalize()
        return labels.index(want) if want in labels else None
    if not labels:
        return None
    if last_label in labels:
        return labels.index(last_label)      # stay on the same hand while both are up
    return 0


# --- calibration ---------------------------------------------------------------

def _angle(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError('%r is not a number' % (v,))
    return max(0, min(180, round_half_up(v)))


def load_calibration(path=CAL_PATH):
    """[(open, closed)] servo angles per finger. Writes defaults if the file is missing."""
    if not path.exists():
        path.write_text('{\n' + ',\n'.join('  "%s": [0, 180]' % name for name in NAMES) + '\n}\n')
        print('Created %s: each finger is [open angle, closed angle]. Edit it to fit your hand.' % path.name)
    try:
        data = json.loads(path.read_text())
        cal = []
        for name in NAMES:
            open_a, closed_a = data[name]
            cal.append((_angle(open_a), _angle(closed_a)))
        return cal
    except (ValueError, KeyError, TypeError) as e:
        sys.exit('%s is not valid (%s). Expected {"thumb": [0, 180], "index": [0, 180], ...} '
                 'with angles 0-180. Delete the file to get the defaults back.' % (path.name, e))


# --- the serial link -----------------------------------------------------------

class RobotLink:
    """The serial line to the Arduino. With no port it is a preview that sends nothing."""

    def __init__(self, ser=None, clock=time.monotonic):
        self.ser = ser
        self.state = 'preview' if ser is None else 'waiting'    # preview | waiting | ready | lost
        self.sent = None
        self.last_send = -1e9
        self.buf = b''
        self.opened_at = clock()

    @classmethod
    def open(cls, port):
        try:
            return cls(serial.Serial(port, BAUD, timeout=0, write_timeout=0.2))
        except (serial.SerialException, OSError) as e:
            sys.exit('Could not open %s (%s).\nClose the Arduino Serial Monitor or anything else '
                     'using the port, check the cable, and try again.' % (port, e))

    def status(self, now):
        if self.state == 'preview':
            return 'Robot: preview only (run with --port auto to drive it)', DIM
        if self.state == 'ready':
            return 'Robot: ready, streaming', TEAL
        if self.state == 'lost':
            return 'Robot: connection lost (unplugged?)', BAD
        if now - self.opened_at > READY_WAIT_S:
            return 'Robot: connected, no reply - is robot-hand.ino uploaded?', BAD
        return 'Robot: connected, waiting for it...', TEXT

    def poll(self):
        """Read anything the board said; its READY banner proves the right sketch is running."""
        if self.state not in ('waiting', 'ready'):
            return
        try:
            data = self.ser.read(256)
        except (serial.SerialException, OSError):
            self._lost()
            return
        if not data:
            return
        self.buf = (self.buf + data)[-512:]
        while b'\n' in self.buf:
            line, self.buf = self.buf.split(b'\n', 1)
            if line.strip().startswith(b'HAND-MIRROR READY'):
                self.state = 'ready'

    def send(self, angles, now):
        if self.state not in ('waiting', 'ready') or now - self.last_send < SEND_S:
            return False
        line = protocol_line(angles)
        if line == self.sent and now - self.last_send < KEEPALIVE_S:
            return False
        try:
            self.ser.write(line.encode('ascii'))
        except (serial.SerialException, OSError):
            self._lost()
            return False
        self.sent, self.last_send = line, now
        return True

    def _lost(self):
        self.state = 'lost'
        self.close()

    def close(self):
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass


def arduino_ports():
    keys = ('usbmodem', 'usbserial', 'wchusbserial', 'ttyACM', 'ttyUSB')
    return [p for p in list_ports.comports() if any(k in p.device for k in keys)]


def resolve_port(port):
    if port != 'auto':
        return port
    found = arduino_ports()
    if len(found) == 1:
        print('Using %s (%s)' % (found[0].device, found[0].description))
        return found[0].device
    if not found:
        sys.exit('No Arduino found. Plug it in by USB (a data cable, not charge-only), '
                 'or run with --list to see every port.')
    sys.exit('Several possible boards: %s\nPick one with --port.' % ', '.join(p.device for p in found))


# --- setup ---------------------------------------------------------------------

def ensure_model():
    if MODEL_PATH.exists():
        return
    print('Downloading the hand-tracking model (about 8 MB, first run only)...')
    part = MODEL_PATH.with_suffix('.part')
    try:
        urllib.request.urlretrieve(MODEL_URL, str(part))
        part.replace(MODEL_PATH)
    except OSError as e:
        part.unlink(missing_ok=True)
        sys.exit('Could not download the model (%s). Check your connection and run again.' % e)


def open_camera(source):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if source.isdigit():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        if source.isdigit():
            sys.exit('Could not open camera %s. macOS may be blocking it: System Preferences > '
                     'Security & Privacy > Camera, allow your terminal app (or VS Code), then run '
                     'again. Close other apps using the camera too.' % source)
        sys.exit('Could not open video file %s.' % source)
    return cap


# --- drawing -------------------------------------------------------------------

def draw(frame, result, chosen, curls, angles, status, fps):
    h, w = frame.shape[:2]
    for i, hand in enumerate(result.hand_landmarks if result else []):
        color = TEAL if i == chosen else GREY
        pts = [(int(p.x * w), int(p.y * h)) for p in hand]
        for a, b in CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, p, 4, color, -1, cv2.LINE_AA)

    # Dark bands top and bottom so the text reads over any background.
    panel = 92
    shade = frame.copy()
    cv2.rectangle(shade, (0, 0), (w, 72), (11, 10, 10), -1)
    cv2.rectangle(shade, (0, h - panel), (w, h), (11, 10, 10), -1)
    cv2.addWeighted(shade, 0.85, frame, 0.15, 0, frame)
    col = w // 5
    for f in range(5):
        x0, bw = f * col + 16, col - 32
        cv2.putText(frame, NAMES[f].upper(), (x0, h - panel + 24), FONT, 0.45, GREY, 1, cv2.LINE_AA)
        cv2.putText(frame, '%d deg' % angles[f], (x0, h - panel + 54), FONT, 0.7, TEXT, 2, cv2.LINE_AA)
        y = h - 24
        cv2.rectangle(frame, (x0, y), (x0 + bw, y + 6), (58, 49, 49), -1)
        cv2.rectangle(frame, (x0, y), (x0 + int(bw * curls[f]), y + 6), TEAL, -1)

    text, color = status
    cv2.putText(frame, text, (16, 32), FONT, 0.6, color, 2, cv2.LINE_AA)
    cv2.putText(frame, '%2.0f fps' % fps, (w - 96, 32), FONT, 0.6, GREY, 1, cv2.LINE_AA)
    cv2.putText(frame, 'o open   f fist   q quit', (16, 60), FONT, 0.5, GREY, 1, cv2.LINE_AA)
    return frame


# --- main loop -----------------------------------------------------------------

def parse_args(argv):
    ap = argparse.ArgumentParser(description='Copy your hand onto an Arduino robot hand.')
    ap.add_argument('--port', help="serial port of the Arduino, or 'auto' to find it")
    ap.add_argument('--list', action='store_true', help='list serial ports and exit')
    ap.add_argument('--hand', choices=['any', 'right', 'left'], default='any', help='which of your hands to copy')
    ap.add_argument('--camera', default='0', help='camera number, or a video file to play instead')
    ap.add_argument('--no-window', action='store_true', help='no preview window; print the angles instead')
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.list:
        ports = list_ports.comports()
        for p in ports:
            print('%-32s %s' % (p.device, p.description))
        if not ports:
            print('No serial ports found.')
        return

    cal = load_calibration()
    ensure_model()
    link = RobotLink() if args.port is None else RobotLink.open(resolve_port(args.port))
    cap = open_camera(args.camera)
    is_file = not args.camera.isdigit()
    landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6))

    smooth = OneEuro()
    curls = [0.0] * 5
    last_seen = -1e9
    last_label = None
    test_pose, test_until = None, 0.0
    ts_ms = 0
    fps, fps_n, fps_t0 = 0.0, 0, time.monotonic()
    last_print = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if is_file:
                    break
                sys.exit('The camera stopped sending frames. Is another app using it?')
            now = time.monotonic()

            # Mirror first: it's what you expect to see, and what MediaPipe's
            # left/right labels assume.
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts_ms = max(ts_ms + 1, int(now * 1000))     # VIDEO mode needs rising timestamps
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
            chosen = pick_hand(result.handedness, args.hand, last_label)

            if test_pose and now < test_until:
                curls = [1.0 if test_pose == 'fist' else 0.0] * 5
            else:
                test_pose = None
                if chosen is not None:
                    last_label = result.handedness[chosen][0].category_name
                    if now - last_seen > IDLE_S:
                        smooth.reset()                  # a hand came back: snap to it
                    raw = finger_curls([(p.x, p.y, p.z) for p in result.hand_world_landmarks[chosen]])
                    curls = smooth(raw, now)
                    last_seen = now
                elif now - last_seen > IDLE_S:
                    curls = [0.0] * 5                   # hand gone: relax open
                # else: a brief tracking dropout -- hold still

            angles = curls_to_angles(curls, cal)
            link.poll()
            link.send(angles, now)

            fps_n += 1
            if now - fps_t0 >= 1.0:
                fps, fps_n, fps_t0 = fps_n / (now - fps_t0), 0, now

            if args.no_window:
                if now - last_print >= 1.0:
                    last_print = now
                    print('  '.join('%s %3d' % (n, a) for n, a in zip(NAMES, angles)),
                          ' | ' + link.status(now)[0], flush=True)
                continue

            cv2.imshow(WINDOW, draw(frame, result, chosen, curls, angles, link.status(now), fps))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord('o'), ord('f')):
                test_pose, test_until = ('fist' if key == ord('f') else 'open'), now + TEST_S
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        landmarker.close()
        link.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
