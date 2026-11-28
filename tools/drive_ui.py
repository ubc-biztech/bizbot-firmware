"""Drive BizBot to waypoints from a browser page: click points on the map, press Go, and the robot follows them with
pure pursuit on its own dead reckoning. The navigation runs ON THE ROBOT (firmware/src/control/Navigator.cpp; the sim
robot runs the same code): this page uploads the path once (NAV_CLEAR, NAV_POINT ..., NAV_GO) and shows what the robot
reports, so Wi-Fi delays do not reach the steering or the stops.

    .venv/bin/python -u tools/drive_ui.py --transport wifi      (what `make drive` runs)

Owns the robot connection (same transports as keyboard_controls.py), sends ENABLE on connect and keeps the link alive
(STOP while idle, NAV_KEEP while navigating: the robot stops navigating after 3 s with no command), and serves the page
in drive_ui.html. Every robot line is printed as `< line`, so piping through tee gives the same log as
keyboard_controls.py; keepalives are printed once per change, the robot's navigation events (NAV lines) as `# NAV ...`,
and each Go as `# NAV go: ...` with the waypoints and settings. Ctrl-C sends DISABLE. The page opens by itself unless a
tab from an earlier run is still open (it reconnects).

Modes (M toggles): waypoints (above) or WASD: W/S drive at the cruise speed, A/D steer (flipped while reversing), held
keys only count while the page keeps repeating them. The target ramps up at ramp_rpm_s; on release it ramps down
(2x faster to min_rpm, then 10 rpm/s as the robot's navigator stops) with the policy's integral zeroed (RL_ZERO) when
the final ramp starts and when it reaches 0, so it holds where it stopped.

Pose: the robot's (NV lines, 10 per second): x forward and y left of where it stood at connect (or "Set origin"),
heading counter-clockwise in degrees. The robot stops navigating if the page stops polling for 1 s (NAV_STOP from
here), on Stop, Space, DISABLE, or a dropped connection.
"""

import argparse
import json
import math
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import serial

from keyboard_controls import DEFAULT_WIFI_HOST, DEFAULT_WIFI_PORT, open_transport

SEND_INTERVAL_S = 0.2      # keepalive (STOP idle, NAV_KEEP navigating), as keyboard_controls.py
DRIVE_TICK_S = 0.05        # WASD: DRIVE resent this often while the target ramps or a key is held
INPUT_EXPIRY_S = 0.35      # WASD: held keys count only while the page keeps repeating them (it does every 0.1 s)
WASD_STEER = 40.0          # A/D steer (the old drive page's)
STOP_RAMP_RPM_S = 10.0     # final stop ramp, as the robot's navigator (Navigator.cpp STOP_RAMP_RPM_S)
SPEED_DOWN_FACTOR = 2.0    # above min_rpm the target falls this many times faster than it rises (Navigator.cpp)
TELEMETRY_STALE_S = 0.5    # no NV line for this long: the pose shown is stale
PAGE_STALE_S = 1.0         # the page stopped polling (closed, hidden, frozen) while navigating: stop
GO_CONFIRM_S = 3.0         # the robot has not reported navigating this long after Go: give up waiting
MAX_TARGET_RPM = 150.0     # firmware limits (config.h)
MAX_TURN_COMMAND = 200.0
DEFAULT_WHEEL_MM = 160.0
MAX_WAYPOINTS = 32         # Navigator.h MAX_POINTS
MAX_COORD_M = 100.0
ACTIVE = ("driving", "turning", "settling", "correcting")   # robot navigation states that drive it
TRAIL_STEP_M = 0.02
TRAIL_MAX = 5000
QUIET_REPLIES = ("OK STOP", "OK DRIVE", "OK SERVO_PING")
SERVO_IDS = (1, 2, 3)        # firmware ServoControl: SERVO <1-3> <0-180>, released 2 s after the last SERVO/SERVO_PING

# name: (default, min, max), as the robot's (Navigator.cpp PARAMS); sent with NAV_SET
PARAMS = {
    "cruise_rpm": (40.0, 0.0, MAX_TARGET_RPM),   # wheel speed along the path
    "lookahead_m": (0.6, 0.2, 3.0),              # pure pursuit lookahead
    "arrive_m": (0.15, 0.05, 1.0),               # within this of the last waypoint: done
    "slow_m": (1.0, 0.0, 3.0),                   # slow down over this distance before the stop point ...
    "min_rpm": (15.0, 0.0, 60.0),                # ... to this approach speed (also the correction speed)
    "stop_lead_m": (0.08, 0.0, 0.6),             # start the stop this far before the point (plus the ramp's roll)
    "ramp_rpm_s": (25.0, 5.0, 300.0),            # fastest rise of the commanded speed (the policy speeds up ~20-25 rpm/s)
    "turn_rpm": (15.0, 0.0, 60.0),               # speed while turning toward a target far off the nose
    "max_turn_dps": (45.0, 5.0, 90.0),           # yaw rate limit (also limited to what the steer limit gives)
    "max_steer": (60.0, 0.0, MAX_TURN_COMMAND),  # steer limit at 60 rpm and faster
    "max_steer_slow": (120.0, 0.0, MAX_TURN_COMMAND),   # steer limit at 20 rpm and slower
    "kff": (3.0, 0.0, 20.0),                     # steer per deg/s of wanted yaw rate (1 / 0.32 measured)
    "kp": (1.0, 0.0, 20.0),                      # steer per deg/s of yaw-rate error
    "ki": (0.5, 0.0, 20.0),                      # steer per deg of accumulated yaw-rate error
}


_print_lock = threading.Lock()


def say(text):
    """One whole line to stdout (the log): the receive and keepalive threads both print, and print() writes the text
    and its newline separately, so unlocked lines could merge."""
    with _print_lock:
        print(text, flush=True)


class Robot:
    def __init__(self, transport):
        self.transport = transport
        self.running = threading.Event()
        self.running.set()
        self.lock = threading.Lock()
        self.write_lock = threading.Lock()
        self.command_lock = threading.RLock()   # a keepalive's choice and send, or a whole Go upload, go out together
        self.rl = None               # latest RL line: pitch, wheel rpm, battery, command, policy us
        self.rl_at = 0.0
        self.enabled = False         # from the OK ENABLED / OK DISABLED / ERR DISABLED replies
        self.trim = None             # pitch trim (deg) from the STATE / OK SET_TRIM / OK ZERO_IMU replies
        self.trim_sent = None        # last trim sent with SET_TRIM, to 4 decimals
        self.wheel_mm = DEFAULT_WHEEL_MM
        self.sim = False             # the far end said sim=1 (model/mj/sim_robot.py)
        self.onboard = None          # the robot navigates itself (STATE nav=1); None until STATE arrives
        self.log = deque(maxlen=40)
        self.log_seq = 0
        self.page_seen = 0.0
        self.params = {name: spec[0] for name, spec in PARAMS.items()}
        # what the robot reports (NV lines)
        self.nv = None
        self.nv_at = 0.0
        self.x = self.y = self.heading = 0.0
        self.trail = []
        self.trail_epoch = 1
        # navigation, as seen from here
        self.waypoints = []
        self.path = None             # start pose + waypoints of the last Go, for the map
        self.navigating = False      # from Go until the robot reports it is done (keepalive: NAV_KEEP, not STOP)
        self.go_at = 0.0
        self.seen_active = False     # the robot has reported an active state since Go
        self.nav_reason = ""
        self.servos = {i: None for i in SERVO_IDS}   # angle the robot confirmed holding (OK SERVO), None = released
        # WASD driving
        self.mode = "waypoint"
        self.keys = (0, 0)           # (direction, turn) from the page, each -1/0/1
        self.keys_at = 0.0
        self.keys_changed = threading.Event()
        self.drive_rpm = 0.0         # ramped target sent with DRIVE
        self.drive_steer = 0.0
        self.final_ramp = False      # RL_ZERO sent at the start of the final stop ramp

    def note(self, text):
        with self.lock:
            if self.log and self.log[-1][1] == text:
                return
            self.log_seq += 1
            self.log.append((self.log_seq, text))

    def event(self, text):
        say(f"# NAV {text}  @{time.time():.3f}")
        self.note("NAV " + text)

    def send(self, command, echo=True):
        if echo:
            say(f"> {command}")
            self.note("> " + command)
        with self.write_lock:
            self.transport.send_line(command)

    # ---- telemetry -------------------------------------------------------------------------------------------------

    def receive_loop(self):
        while self.running.is_set():
            try:
                line = self.transport.read_line()
            except (OSError, serial.SerialException, ConnectionError) as error:
                print(f"Connection lost while receiving: {error}", file=sys.stderr, flush=True)
                self.running.clear()
                return
            line = line.strip() if line else ""
            if not line or line in QUIET_REPLIES:
                continue
            say(f"< {line}")
            if line.startswith("RL "):
                self.read_rl(line)
                continue
            if line.startswith("DX "):
                continue
            if line.startswith("NV "):
                self.read_nv(line)
                continue
            if line.startswith("NAV "):
                self.read_nav_event(line[4:])
                continue
            if line.startswith(("STATE ", "OK SET_TRIM ", "OK ZERO_IMU ")):
                self.read_trim(line)
            if line.startswith("STATE "):
                self.read_wheel(line)
                self.sim = " sim=1" in line   # model/mj/sim_robot.py, not the robot
                self.onboard = " nav=1" in line
            if line.startswith("ERR ") and self.navigating and not self.seen_active:
                with self.lock:   # NAV_GO (or an upload line before it) was refused
                    self.navigating = False
                    self.nav_reason = f"robot refused: {line}"
            if line.startswith(("OK SERVO ", "OK SERVO_OFF")):
                self.read_servo(line)
            if line == "OK ENABLED":
                self.enabled = True
            elif line in ("OK DISABLED", "ERR DISABLED") or line.startswith("FAULT"):
                self.enabled = False
            self.note(line)

    def read_trim(self, line):
        for part in line.split():
            if part.startswith("trim="):
                try:
                    value = float(part[5:])
                except ValueError:
                    return
                if math.isfinite(value):
                    with self.lock:   # the robot echoes 2 decimals but keeps what was sent: keep the exact value if it matches
                        sent = self.trim_sent
                        self.trim = sent if sent is not None and abs(round(sent, 2) - value) < 0.006 else value
                return

    def read_servo(self, line):
        parts = line.split()
        try:
            with self.lock:
                if parts[1] == "SERVO" and len(parts) == 4 and int(parts[2]) in self.servos:
                    self.servos[int(parts[2])] = float(parts[3])
                elif parts[1] == "SERVO_OFF" and len(parts) == 2:
                    self.servos = {i: None for i in SERVO_IDS}
                elif parts[1] == "SERVO_OFF" and len(parts) == 3 and int(parts[2]) in self.servos:
                    self.servos[int(parts[2])] = None
        except ValueError:
            return

    def read_wheel(self, line):
        for part in line.split():
            if part.startswith("wheel_mm="):
                try:
                    value = float(part[9:])
                except ValueError:
                    return
                if math.isfinite(value) and 50.0 <= value <= 500.0:
                    with self.lock:
                        self.wheel_mm = value
                return

    def read_rl(self, line):
        # RL <ms> <pitch_deg> <accel_fwd> <wheel_rpm> <battery_v> <pid_cmd> <rl_cmd> <us>
        try:
            v = [float(x) for x in line.split()[1:]]
            rl = {"pitch": v[1], "wheel_rpm": v[3], "battery": v[4], "command": v[6], "policy_us": v[7]}
        except (ValueError, IndexError):
            return
        with self.lock:
            self.rl, self.rl_at = rl, time.monotonic()

    def read_nv(self, line):
        # NV <ms> <state> <x> <y> <heading> <target> <steer> <dist_goal> <passed> <corrections> <w_des> <w_meas>
        #    <lookahead x> <lookahead y> <owed m>
        parts = line.split()
        try:
            v = [float(x) for x in parts[3:]]
            nv = {"state": parts[2], "x": v[0], "y": v[1], "heading": v[2], "target": v[3], "steer": v[4],
                  "dist_goal": v[5], "passed": int(v[6]), "corrections": int(v[7]), "w_des": v[8], "w_meas": v[9],
                  "lookahead": [v[10], v[11]], "owed": v[12]}
        except (ValueError, IndexError):
            return
        with self.lock:
            self.nv, self.nv_at = nv, time.monotonic()
            self.x, self.y, self.heading = nv["x"], nv["y"], nv["heading"]
            if nv["state"] in ACTIVE:
                if self.navigating:
                    self.seen_active = True
            elif self.navigating and (self.seen_active or time.monotonic() - self.go_at > GO_CONFIRM_S):
                self.navigating = False   # the robot is done (or never started)
            if not self.trail or math.hypot(self.x - self.trail[-1][0], self.y - self.trail[-1][1]) >= TRAIL_STEP_M:
                self.trail.append((round(self.x, 3), round(self.y, 3)))
                if len(self.trail) > TRAIL_MAX:
                    self.trail = self.trail[len(self.trail) // 2:]
                    self.trail_epoch += 1

    def read_nav_event(self, text):
        self.event(text)
        if text.startswith(("arrived: ", "stopped: ")):
            with self.lock:
                self.nav_reason = text.split(": ", 1)[1]

    def is_enabled(self):
        return self.enabled or time.monotonic() - self.rl_at <= 0.5

    # ---- navigation ------------------------------------------------------------------------------------------------

    def stop_nav(self, reason):
        with self.command_lock:
            with self.lock:
                was = self.navigating
                self.navigating = False
                if was:
                    self.nav_reason = reason
            self.send("NAV_STOP")
        if was:
            say(f"# NAV page: {reason}  @{time.time():.3f}")

    def start_nav(self):
        with self.lock:
            if self.navigating:
                return
            if not self.waypoints:
                raise ValueError("No waypoints")
            if self.mode != "waypoint":
                raise ValueError("Switch to waypoint mode (M) first")
            if self.onboard is False:
                raise ValueError("This robot firmware cannot navigate by itself: flash the current firmware")
            if not self.is_enabled() or time.monotonic() - self.nv_at > TELEMETRY_STALE_S:
                raise ValueError("Not balancing")
            points = [list(p) for p in self.waypoints]
            start = (self.x, self.y, self.heading)
            params = dict(self.params)
        with self.command_lock:   # no STOP keepalive can land between NAV_GO and the next NAV_KEEP
            self.send("NAV_CLEAR")
            for px, py in points:
                self.send(f"NAV_POINT {px:.3f} {py:.3f}")
            for key, value in params.items():
                self.send(f"NAV_SET {key} {value:.4f}", echo=False)
            with self.lock:
                self.path = [[start[0], start[1]]] + points
                self.navigating, self.seen_active, self.go_at, self.nav_reason = True, False, time.monotonic(), ""
            self.send("NAV_GO")
        settings = json.dumps({k: round(v, 3) for k, v in params.items()})
        self.event(f"go: {len(points)} waypoints from x {start[0]:.2f} y {start[1]:.2f} heading {start[2]:.0f}: "
                   f"{json.dumps(points)} settings {settings}")

    def live_keys(self):
        with self.lock:
            live = self.mode == "wasd" and time.monotonic() - self.keys_at <= INPUT_EXPIRY_S
            return self.keys if live else (0, 0)

    def drive_step(self, dt):
        """One WASD ramp step: the next DRIVE/STOP command, and whether to send RL_ZERO before it (a stop ramp's
        final part starts, or the robot is stopped)."""
        direction, turn = self.live_keys()
        if not self.is_enabled():   # the robot refuses DRIVE while disabled (and zeroed its target): just STOP
            with self.lock:
                self.drive_rpm = self.drive_steer = 0.0
                self.final_ramp = False
            return "STOP", False
        with self.lock:
            cruise, up, slow = self.params["cruise_rpm"], self.params["ramp_rpm_s"], self.params["min_rpm"]
            rpm = self.drive_rpm
        want = direction * cruise
        zero = False
        if want and (rpm == 0 or math.copysign(1, want) == math.copysign(1, rpm)) and abs(want) >= abs(rpm):
            rpm = math.copysign(min(abs(want), abs(rpm) + up * dt), want)   # speeding up (or holding cruise)
            self.final_ramp = False
        elif rpm:
            goal = want if want and math.copysign(1, want) == math.copysign(1, rpm) else 0.0   # slower, or through 0
            fast = abs(rpm) > max(slow, abs(goal))
            rate = SPEED_DOWN_FACTOR * up if fast else STOP_RAMP_RPM_S
            new = math.copysign(max(abs(goal), abs(rpm) - rate * dt), rpm)
            if goal == 0.0 and abs(new) <= slow and not self.final_ramp:
                self.final_ramp = zero = True      # the final ramp starts: forget the lag (as the navigator)
            if new == 0.0:
                self.final_ramp = False
                zero = True                        # stopped: forget what the ramp left, then hold here
            rpm = new
        steer = turn * WASD_STEER * (-1 if (direction or rpm) < 0 else 1) + 0.0   # reversing turns like a car
        with self.lock:
            was_driving = self.drive_rpm != 0.0 or self.drive_steer != 0.0
            self.drive_rpm, self.drive_steer = rpm, steer
        if rpm or steer:
            return f"DRIVE {rpm:.1f} {steer:.1f}", zero
        return "STOP", zero or was_driving         # turning in place ended: zero too

    def keepalive_loop(self):
        last = None
        last_at = time.monotonic()
        while self.running.is_set():
            with self.lock:
                page_gone = self.navigating and time.monotonic() - self.page_seen > PAGE_STALE_S
            if page_gone:
                self.stop_nav("page closed or hidden")
            now = time.monotonic()
            dt, last_at = min(now - last_at, 0.25), now
            with self.command_lock:
                with self.lock:
                    navigating = self.navigating
                zero = False
                if navigating:
                    command = "NAV_KEEP"
                else:
                    command, zero = self.drive_step(dt)
                if command != last:
                    say(f"> {command}  @{time.time():.3f}")   # logged once per change
                    last = command
                try:
                    if zero:
                        self.send("RL_ZERO")
                    self.send(command, echo=False)
                    with self.lock:
                        holding = any(a is not None for a in self.servos.values())
                    if holding:   # the robot releases the servos 2 s after the last servo command
                        self.send("SERVO_PING", echo=False)
                except (OSError, serial.SerialException) as error:
                    print(f"Connection lost while sending: {error}", file=sys.stderr, flush=True)
                    self.running.clear()
                    return
            with self.lock:
                moving = self.drive_rpm != 0.0 or self.drive_steer != 0.0
            busy = moving or self.live_keys() != (0, 0)
            self.keys_changed.wait(DRIVE_TICK_S if busy else SEND_INTERVAL_S)
            self.keys_changed.clear()

    # ---- page ------------------------------------------------------------------------------------------------------

    def snapshot(self, epoch, have):
        now = time.monotonic()
        with self.lock:
            enabled = self.is_enabled()
            rl = self.rl if now - self.rl_at <= 0.5 else None   # RL lines stop when disabled
            rpm = rl["wheel_rpm"] if rl else None
            diameter_m = self.wheel_mm / 1000.0
            nv = self.nv if self.nv and now - self.nv_at <= TELEMETRY_STALE_S else None
            robot_state = nv["state"] if nv else "idle"
            nav_state = "driving" if self.navigating and robot_state not in ACTIVE else robot_state
            target, steer = (nv["target"], nv["steer"]) if nv else (0.0, 0.0)
            status = ("Disabled" if not enabled else
                      "Turning to the path" if nav_state == "turning" else
                      "Following waypoints" if nav_state in ACTIVE else "Balancing")
            start = have if epoch == self.trail_epoch and 0 <= have <= len(self.trail) else 0
            nav = {"state": nav_state, "reason": self.nav_reason,
                   "path": self.path if nav_state in ACTIVE else None}
            if nv and nav_state in ACTIVE:
                nav.update(passed=nv["passed"], corrections=nv["corrections"], w_des=nv["w_des"], w_meas=nv["w_meas"],
                           remaining=nv["dist_goal"], dist_goal=nv["dist_goal"], lookahead=nv["lookahead"])
            return {
                "connected": self.running.is_set(), "link": self.transport.description, "sim": self.sim,
                "enabled": enabled, "status": status, "trim": self.trim,
                "target": target, "steer": steer,
                "pitch": rl["pitch"] if rl else None, "wheel_rpm": rpm,
                "speed": rpm / 60.0 * math.pi * diameter_m if rpm is not None else None,
                "target_speed": target / 60.0 * math.pi * diameter_m,
                "battery": rl["battery"] if rl else None,
                "command": rl["command"] if rl else None,
                "policy_us": rl["policy_us"] if rl else None,
                "pose": {"x": self.x, "y": self.y, "heading": self.heading, "live": nv is not None, "gaps": 0},
                "yaw_rate": nv["w_meas"] if nv else 0.0,
                "owed_m": nv["owed"] if nv else 0.0,
                "trail": {"epoch": self.trail_epoch, "start": start, "points": self.trail[start:]},
                "waypoints": self.waypoints,
                "nav": nav,
                "params": self.params,
                "servos": {str(i): a for i, a in self.servos.items()},
                "mode": self.mode, "drive": {"rpm": self.drive_rpm, "steer": self.drive_steer},
                "log": list(self.log),
            }

    def command(self, data):
        name = data["name"]
        if name in ("enable", "disable"):
            if name == "disable":
                with self.lock:
                    self.navigating = False
                    self.keys = (0, 0)
                    self.drive_rpm = self.drive_steer = 0.0   # DISABLE zeroes the robot's target too
                    self.final_ramp = False
            self.send(name.upper())
        elif name == "go":
            self.start_nav()
        elif name == "stop":
            self.stop_nav("stopped from the page")
        elif name == "waypoints":
            points = data["points"]
            if not isinstance(points, list) or len(points) > MAX_WAYPOINTS:
                raise ValueError(f"At most {MAX_WAYPOINTS} waypoints")
            clean = []
            for point in points:
                if not isinstance(point, list) or len(point) != 2:
                    raise ValueError("Invalid waypoint")
                px, py = float(point[0]), float(point[1])
                if not (math.isfinite(px) and math.isfinite(py)) or max(abs(px), abs(py)) > MAX_COORD_M:
                    raise ValueError("Invalid waypoint")
                clean.append([round(px, 3), round(py, 3)])
            with self.lock:
                if self.navigating:
                    raise ValueError("Stop before editing waypoints")
                self.waypoints = clean
        elif name == "origin":
            with self.lock:
                if self.navigating:
                    raise ValueError("Stop before moving the origin")
                self.x = self.y = self.heading = 0.0
                self.trail = []
                self.trail_epoch += 1
                self.path = None
                self.nav_reason = ""
            self.send("NAV_ORIGIN")
        elif name == "param":
            key, value = data["key"], float(data["value"])
            if key not in PARAMS or not math.isfinite(value) or not PARAMS[key][1] <= value <= PARAMS[key][2]:
                raise ValueError("Invalid value")
            with self.lock:
                self.params[key] = value
            self.send(f"NAV_SET {key} {value:.4f}")   # applies at once, also mid-run
        elif name == "trim_step":
            step = float(data["value"])
            if not math.isfinite(step) or abs(step) > 1.0:
                raise ValueError("Invalid value")
            with self.lock:
                if self.trim is None:
                    raise ValueError("Trim not known yet")
                self.trim = self.trim_sent = round(self.trim + step, 4)   # the robot's OK SET_TRIM reply confirms it
                trim = self.trim
            self.send(f"SET_TRIM {trim:.4f}")
        elif name == "trim_set":
            trim = round(float(data["value"]), 4)
            if not math.isfinite(trim) or not -15.0 <= trim <= 15.0:   # the firmware's SET_TRIM range
                raise ValueError("Trim must be within -15..15 deg")
            with self.lock:
                self.trim = self.trim_sent = trim
            self.send(f"SET_TRIM {trim:.4f}")
        elif name == "mode":
            mode = data["mode"]
            if mode not in ("waypoint", "wasd"):
                raise ValueError("Unknown mode")
            if mode == "wasd" and self.navigating:
                self.stop_nav("switched to WASD")
            with self.lock:
                self.mode = mode
                self.keys = (0, 0)   # switching to waypoints mid-drive: the ramp still stops it
            self.keys_changed.set()
            say(f"# MODE {mode}  @{time.time():.3f}")
        elif name == "keys":
            direction, turn = data["direction"], data["turn"]
            if type(direction) is not int or type(turn) is not int or direction not in (-1, 0, 1) or turn not in (-1, 0, 1):
                raise ValueError("Invalid keys")
            with self.lock:
                if self.mode != "wasd":
                    return
                changed = (direction, turn) != self.keys
                self.keys, self.keys_at = (direction, turn), time.monotonic()
            if changed:
                self.keys_changed.set()   # send at once, not on the next keepalive
        elif name == "servo":
            servo, angle = int(data["id"]), float(data["angle"])
            if servo not in SERVO_IDS or not math.isfinite(angle) or not 0.0 <= angle <= 180.0:
                raise ValueError("Servo 1-3, angle 0-180")
            self.send(f"SERVO {servo} {angle:.1f}")
        elif name == "servo_off":
            servo = data.get("id")
            if servo is None:
                self.send("SERVO_OFF")
            elif int(servo) in SERVO_IDS:
                self.send(f"SERVO_OFF {int(servo)}")
            else:
                raise ValueError("Servo 1-3")
        else:
            raise ValueError("Unknown command")


def serve(robot, ui_port):
    page = Path(__file__).with_name("drive_ui.html").read_bytes()
    url = f"http://127.0.0.1:{ui_port}"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body, content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parts = urlparse(self.path)
            if parts.path == "/":
                self.reply(200, page, "text/html; charset=utf-8")
            elif parts.path == "/state":
                query = parse_qs(parts.query)
                try:
                    epoch = int(query.get("epoch", ["0"])[0])
                    have = int(query.get("have", ["0"])[0])
                except ValueError:
                    epoch = have = 0
                robot.page_seen = time.monotonic()
                self.reply(200, json.dumps(robot.snapshot(epoch, have)).encode())
            else:
                self.reply(404, b"{}")

        def do_POST(self):
            if self.path != "/command":
                self.reply(404, b"{}")
                return
            if self.headers.get("Origin") not in (None, url, f"http://localhost:{ui_port}"):
                self.reply(403, b"{}")
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16384:
                    raise ValueError("Invalid request size")
                robot.command(json.loads(self.rfile.read(size)))
            except (ValueError, TypeError, KeyError, AttributeError) as error:
                message = str(error) if isinstance(error, ValueError) and str(error)[:1].isupper() else "Invalid control value"
                self.reply(400, json.dumps({"error": message}).encode())
                return
            except (OSError, serial.SerialException):
                self.reply(503, b'{"error":"Robot connection lost"}')
                return
            self.reply(202, b"{}")

    server = ThreadingHTTPServer(("127.0.0.1", ui_port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, url


def parse_args():
    parser = argparse.ArgumentParser(description="Browser waypoint drive page for BizBot.")
    parser.add_argument("--transport", choices=("serial", "wifi"), default="serial",
                        help="control connection to use (default: serial)")
    parser.add_argument("--serial-port", help="USB serial device; auto-detected when omitted")
    parser.add_argument("--host", default=DEFAULT_WIFI_HOST,
                        help=f"ESP32 Wi-Fi IP address (default: {DEFAULT_WIFI_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_WIFI_PORT,
                        help=f"ESP32 TCP control port (default: {DEFAULT_WIFI_PORT})")
    parser.add_argument("--ui-port", type=int, default=8766, help="port the page is served on (default: 8766)")
    parser.add_argument("--no-open", action="store_true", help="never open the browser")
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        robot = Robot(open_transport(args))
    except (OSError, serial.SerialException) as error:
        print(f"Connection error: {error}", file=sys.stderr)
        print("Check the USB port or connect to the BizBot-Control Wi-Fi network.", file=sys.stderr)
        sys.exit(1)
    try:
        server, url = serve(robot, args.ui_port)
    except OSError as error:
        robot.transport.close()
        print(f"Cannot serve the page on port {args.ui_port}: {error}. Is another drive page running?", file=sys.stderr)
        sys.exit(1)
    try:
        robot.send("ENABLE")
        robot.send("GET_STATE")   # its reply carries the saved pitch trim, the wheel size and nav=1
        robot.send("NAV_ORIGIN")  # the map starts where the robot stands now
        for key, value in robot.params.items():   # the robot navigates with the page's settings
            robot.send(f"NAV_SET {key} {value:.4f}", echo=False)
        threads = [threading.Thread(target=f, daemon=True) for f in (robot.keepalive_loop, robot.receive_loop)]
        for t in threads:
            t.start()
        print(f"Drive page: {url}  (Ctrl-C disables balance and quits)", flush=True)
        if not args.no_open:
            time.sleep(1.5)   # a tab left open from an earlier run reconnects within this time
            if not robot.page_seen:
                webbrowser.open(url)
        while robot.running.is_set():
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        robot.running.clear()
        for command in ("DISABLE", "STOP", "DISABLE", "SERVO_OFF"):
            try:
                robot.send(command)
            except (OSError, serial.SerialException):
                break
        server.shutdown()
        robot.transport.close()
        print("Disconnected.")


if __name__ == "__main__":
    main()
