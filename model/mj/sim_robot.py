"""Simulated BizBot behind the robot's Wi-Fi control protocol, so the waypoint page (tools/drive_ui.py) drives the
MuJoCo sim exactly as it drives the robot. `make drive-sim` starts both.

    .venv/bin/python -u model/mj/sim_robot.py --policy <ckpt.pt> --robot <robot.json> [--port 3399]

Balance, speed and braking: the MuJoCo plant (--robot) with the RL policy (--policy; use the one on the robot), stepped
every 10 ms in real time with the DRIVE target. Turning: the plant drives both wheels with one command, so it cannot
turn; the heading follows the steer response measured on the robot (11-24 17:12 log): 0.32 deg/s per steer unit with
the wheels at 20 rpm or more, 0.18 deg/s in place, nothing in place below 100 units (stick-slip), 0.26 s late. The
position moves at the sim's true ground speed along that heading.

Protocol as the firmware: ENABLE, DISABLE, GET_STATE (adds sim=1 rl_zero=1), STOP, DRIVE <rpm> <turn>, RL_ZERO (zero the
policy's integral, so it stops where it is instead of driving out what it lags; not in the firmware yet), SET_TRIM (stored only:
the sim has no IMU offset to trim). RL and DX lines every 10 ms while enabled (DX yaw clockwise-positive in 0.1 deg
steps, as the IMU). No command for 0.5 s: target 0; for 10 s: FAULT COMMAND_TIMEOUT. A fall (|pitch| > 35 deg):
FAULT TILT_LIMIT; the next ENABLE stands the robot up where it fell. One controller connection at a time.
--truth FILE writes the true pose (x, y, heading) as JSON every 0.1 s, for tests.
"""

import argparse
import ctypes
import json
import math
import os
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "sim"), str(REPO / "model" / "mj")]
import torch  # noqa: E402
from bizbot_mj import U, fixed  # noqa: E402
from bizbot_mj.env import BalanceEnv, EnvConfig  # noqa: E402
from ppo import load_policy  # noqa: E402

TURN_GAIN_ROLLING = 0.32    # deg/s per steer unit, wheels at TURN_ROLLING_RPM or more
TURN_GAIN_IN_PLACE = 0.18
TURN_ROLLING_RPM = 20.0
TURN_STICK = 100.0          # in place (under 3 rpm), less steer than this does not turn the robot
TURN_DELAY_S = 0.26
TURN_LAG_S = 0.15
COMMAND_TIMEOUT_S = 0.5     # firmware config.h COMMAND_TIMEOUT_MS
LINK_LOST_S = 10.0          # LINK_LOST_DISABLE_MS
MAX_TARGET_RPM = 150.0
MAX_TURN_COMMAND = 200.0
YAW_START_DEG = 32.6        # any value; the page measures heading from its origin
NAV_SOURCES = [REPO / "firmware" / "src" / "control" / "Navigator.cpp", REPO / "firmware" / "src" / "control" / "Navigator.h",
               REPO / "model" / "mj" / "nav_host.cpp"]
NAV_LIB = Path.home() / ".cache" / "bizbot" / "libbizbot_nav.dylib"


def load_navigator():
    """The robot's navigator (firmware/src/control/Navigator.cpp) through model/mj/nav_host.cpp, built here if needed."""
    if not NAV_LIB.exists() or NAV_LIB.stat().st_mtime < max(f.stat().st_mtime for f in NAV_SOURCES):
        NAV_LIB.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["c++", "-std=c++17", "-O2", "-shared", "-fPIC", "-o", str(NAV_LIB),
                        str(NAV_SOURCES[0]), str(NAV_SOURCES[2])], check=True)
    lib = ctypes.CDLL(str(NAV_LIB))
    lib.nav_add.argtypes = [ctypes.c_float, ctypes.c_float]
    lib.nav_go.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.nav_stop.argtypes = [ctypes.c_char_p]
    lib.nav_set.argtypes = [ctypes.c_char_p, ctypes.c_float]
    lib.nav_state_name.restype = ctypes.c_char_p
    lib.nav_tick.argtypes = [ctypes.c_uint, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_uint,
                             ctypes.POINTER(ctypes.c_float)]
    lib.nav_status.argtypes = [ctypes.POINTER(ctypes.c_float)]
    lib.nav_pop_event.argtypes = [ctypes.c_char_p, ctypes.c_int]
    return lib


class SimRobot:
    def __init__(self, policy, robot, extra):
        torch.set_num_threads(1)
        self.pol, ck = load_policy(Path(policy))
        env_kw = {k: v for k, v in ck["env"].items() if k not in ("n_envs", "episode_s")}
        env_kw.update(target_hold_min_s=1e9, target_hold_max_s=1e9, target_accel_rpm_s=0.0,
                      init_pitch_deg=0.5, init_rate_dps=0.0, init_speed=0.0)
        rob = {**json.load(open(robot)), **extra}
        self.env = BalanceEnv(EnvConfig(n_envs=1, episode_s=1e9, **env_kw),
                              replace(fixed(**rob), push_rate=U(0, 0, 0), change_rate=U(0, 0, 0)), seed=0, scale=0.0)
        self.obs = self.env.reset()
        self.dt = self.env.cfg.policy_dt
        self.wheel_mm = 2000.0 * float(self.env.plant.p["wheel_radius"][0])
        c = self.env.cfg   # the policy's integral, for the page's mirror of it
        self.integral_info = f"rl_integral_limit={c.integral_limit:g} rl_integral_decay={math.exp(-c.policy_dt / c.integral_leak_s):.7f}"
        self.lock = threading.Lock()
        self.enabled = False
        self.target = self.turn = 0.0
        self.trim = 0.0
        self.last_cmd = time.monotonic()
        self.x = self.y = self.heading = self.yaw_rate = 0.0
        self.turn_queue = deque([0.0] * max(1, int(round(TURN_DELAY_S / self.dt))))
        self.ms = 0
        self.zero_request = False   # RL_ZERO: zero the policy's integral before the next step
        self.nav = load_navigator()  # the robot's waypoint navigator (NAV_* commands)
        self.nav_was = False
        self.nav_phase = 0
        self.last_rpm, self.last_yaw = 0.0, YAW_START_DEG
        self.send = None   # set while a controller is connected

    def reply(self, text):
        send = self.send
        if send:
            send(text)

    def handle(self, command):
        parts = command.split()
        with self.lock:
            self.last_cmd = time.monotonic()
            if command == "ENABLE":
                self.enabled = True
                return "OK ENABLED"
            if command == "DISABLE":
                self.nav.nav_balance_off()
                self.enabled = False
                self.target = self.turn = 0.0
                return "OK DISABLED"
            if command == "STOP":
                self.nav.nav_stop(b"STOP command")
                self.target = self.turn = 0.0
                return "OK STOP"
            if command.startswith("NAV_"):
                return self.nav_command(command, parts)
            if command == "RL_ZERO":   # forget the distance the policy owes (its integral), so it stops where it is
                self.zero_request = True
                return "OK RL_ZERO"
            if command == "GET_STATE":
                return (f"STATE enabled={int(self.enabled)} trim={self.trim:.2f} battery=38.70 "
                        f"wheel_mm={self.wheel_mm:.1f} nav=1 wheel_fresh=1 sim=1 rl_zero=1 {self.integral_info}")
            if parts and parts[0] == "DRIVE":
                if not self.enabled:
                    return "ERR DISABLED"
                try:
                    rpm, turn = float(parts[1]), float(parts[2])
                    if len(parts) != 3:
                        raise ValueError
                except (ValueError, IndexError):
                    return "ERR INVALID_ARGUMENTS"
                if not (math.isfinite(rpm) and math.isfinite(turn)) or abs(rpm) > MAX_TARGET_RPM or abs(turn) > MAX_TURN_COMMAND:
                    return "ERR OUT_OF_RANGE"
                self.nav.nav_stop(b"DRIVE command")
                self.target, self.turn = rpm, turn
                return "OK DRIVE"
            if parts and parts[0] == "SET_TRIM" and len(parts) == 2:
                try:
                    self.trim = float(parts[1])
                except ValueError:
                    return "ERR INVALID_ARGUMENTS"
                return f"OK SET_TRIM trim={self.trim:.2f}"
        return "ERR UNKNOWN_COMMAND"

    def nav_command(self, command, parts):
        """As the firmware's CommandParser::handleNavCommand. Called with the lock held."""
        nav = self.nav
        if command == "NAV_KEEP":
            return None
        if command == "NAV_CLEAR":
            return "OK NAV_CLEAR" if nav.nav_clear() else "ERR NAV_ACTIVE"
        if parts[0] == "NAV_POINT":
            try:
                if len(parts) != 3:
                    raise ValueError
                x, y = float(parts[1]), float(parts[2])
            except ValueError:
                return "ERR INVALID_ARGUMENTS"
            if not nav.nav_add(x, y):
                return "ERR NAV_ACTIVE" if nav.nav_active() else "ERR OUT_OF_RANGE"
            return f"OK NAV_POINT {nav.nav_count()}"
        if command == "NAV_GO":
            if not self.enabled:
                return "ERR DISABLED"
            error = ctypes.create_string_buffer(32)
            return "OK NAV_GO" if nav.nav_go(error, 32) else f"ERR {error.value.decode()}"
        if command == "NAV_STOP":
            nav.nav_stop(b"stopped from the page")
            return "OK NAV_STOP"
        if command == "NAV_ORIGIN":
            return "OK NAV_ORIGIN" if nav.nav_origin() else "ERR NAV_ACTIVE"
        if parts[0] == "NAV_SET":
            try:
                if len(parts) != 3:
                    raise ValueError
                value = float(parts[2])
            except ValueError:
                return "ERR INVALID_ARGUMENTS"
            if not nav.nav_set(parts[1].encode(), value):
                return "ERR OUT_OF_RANGE"
            return f"OK NAV_SET {parts[1]} {value:.4f}"
        return "ERR UNKNOWN_COMMAND"

    def tick(self):
        """One 10 ms step. Returns the lines to send."""
        now = time.monotonic()
        lines = []
        with self.lock:
            idle = now - self.last_cmd
            if self.enabled and idle > LINK_LOST_S:
                self.enabled = False
                lines.append("FAULT COMMAND_TIMEOUT")
            navigating = bool(self.nav.nav_active())
            target, turn = (self.target, self.turn) if idle <= COMMAND_TIMEOUT_S or navigating else (0.0, 0.0)
            enabled = self.enabled
            self.ms += int(round(self.dt * 1000))
            if enabled:   # as the firmware: the navigator runs before each policy tick, on the latest readings
                out = (ctypes.c_float * 4)()
                self.nav.nav_tick(self.ms, self.last_rpm, self.last_yaw, self.wheel_mm, int(idle * 1000), out)
                if out[0]:
                    target, turn = float(out[1]), float(out[2])
                    self.target, self.turn = target, turn
                    self.nav_was = True
                elif self.nav_was:
                    self.target = self.turn = target = turn = 0.0
                    self.nav_was = False
                if out[3]:
                    self.zero_request = True
                event = ctypes.create_string_buffer(100)
                while self.nav.nav_pop_event(event, 100):
                    lines.append("NAV " + event.value.decode())
                self.nav_phase += 1
                if self.nav_phase >= 10:
                    self.nav_phase = 0
                    st = (ctypes.c_float * 12)()
                    self.nav.nav_status(st)
                    owed = float(self.env.integral[0]) * math.pi * self.wheel_mm / 1000.0
                    lines.append(f"NV {self.ms} {self.nav.nav_state_name().decode()} {st[0]:.3f} {st[1]:.3f} {st[2]:.1f} "
                                 f"{st[3]:.1f} {st[4]:.1f} {st[5]:.3f} {int(st[6])} {int(st[7])} {st[8]:.1f} {st[9]:.1f} "
                                 f"{st[10]:.3f} {st[11]:.3f} {owed:.3f}")
        if not enabled:
            self.turn_queue.append(0.0)
            self.turn_queue.popleft()
            self.yaw_rate = 0.0
            return lines
        env = self.env
        if self.zero_request:
            self.zero_request = False
            env.integral[:] = 0.0
        env.target[:] = target
        t0 = time.perf_counter()
        action = np.asarray(self.pol(self.obs)).reshape(1)
        us = int((time.perf_counter() - t0) * 1e6)
        self.obs, _, term, _, _ = env.step(action)
        if term[0]:   # the env stands it up again at once; the robot stays disabled until ENABLE
            with self.lock:
                self.enabled = False
                self.target = self.turn = 0.0
                self.nav.nav_balance_off()   # as the firmware's disableRobot()
            self.yaw_rate = 0.0
            return lines + ["FAULT TILT_LIMIT"]
        truth = env.plant.truth()
        speed = float(truth["speed"][0])
        wheel_true_rpm = abs(float(truth["wheel_rate"][0])) * 60.0 / (2.0 * math.pi)
        self.turn_queue.append(turn)
        delayed = self.turn_queue.popleft()
        gain = TURN_GAIN_IN_PLACE + (TURN_GAIN_ROLLING - TURN_GAIN_IN_PLACE) * min(1.0, wheel_true_rpm / TURN_ROLLING_RPM)
        stuck = wheel_true_rpm < 3.0 and abs(delayed) < TURN_STICK
        wanted = 0.0 if stuck else gain * delayed
        self.yaw_rate += (wanted - self.yaw_rate) * self.dt / TURN_LAG_S
        self.heading += self.yaw_rate * self.dt
        h = math.radians(self.heading)
        self.x += speed * math.cos(h) * self.dt
        self.y += speed * math.sin(h) * self.dt
        yaw = round(((YAW_START_DEG - self.heading) + 180.0) % 360.0 - 180.0, 1)   # IMU yaw goes down turning left
        frame = env.hist[0, -1]
        pitch, accel = float(frame[0]) * 10.0, float(frame[1]) * 9.81
        rpm = float(env._wheel_rpm()[0])
        cmd = int(np.trunc(env.u[0] * env.cfg.max_cmd))
        lines.append(f"RL {self.ms} {pitch:.2f} {accel:.3f} {rpm:.1f} 38.70 0 {cmd} {us}")
        lines.append(f"DX 50 1 0 50 1 0 {int(round(rpm))} {-int(round(rpm))} -91.1 {yaw:.1f}")
        self.last_rpm, self.last_yaw = rpm, yaw
        return lines


def serve_controller(sim, conn):
    write_lock = threading.Lock()

    def send(text):
        with write_lock:
            conn.sendall((text + "\n").encode())

    sim.send = send
    buffer = b""
    try:
        while True:
            data = conn.recv(256)
            if not data:
                return
            buffer += data
            while b"\n" in buffer:
                raw, buffer = buffer.split(b"\n", 1)
                command = raw.decode(errors="replace").strip()
                if command:
                    reply = sim.handle(command)
                    if reply:   # NAV_KEEP has none
                        send(reply)
    except OSError:
        return
    finally:
        sim.send = None
        conn.close()


def main():
    parser = argparse.ArgumentParser(description="BizBot sim behind the robot's Wi-Fi control protocol.")
    parser.add_argument("--policy", required=True, help="policy checkpoint (.pt), e.g. the one on the robot")
    parser.add_argument("--robot", required=True, help="robot file (json) for the plant")
    parser.add_argument("--extra", default="{}", help="plant overrides as json")
    parser.add_argument("--port", type=int, default=3399)
    parser.add_argument("--truth", help="write the true pose here every 0.1 s (json)")
    args = parser.parse_args()
    sim = SimRobot(args.policy, args.robot, json.loads(args.extra))
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        server.bind(("127.0.0.1", args.port))
    except OSError as error:
        print(f"Port {args.port} is in use ({error.strerror}): another sim robot (make drive-sim) is probably running. "
              f"Stop it, or use another port: make drive-sim SIM_PORT={args.port + 1}", file=sys.stderr)
        sys.exit(1)
    server.listen(1)

    def accept_loop():
        while True:
            conn, _ = server.accept()
            if sim.send is not None:   # one controller at a time, as the robot
                conn.close()
                continue
            threading.Thread(target=serve_controller, args=(sim, conn), daemon=True).start()

    threading.Thread(target=accept_loop, daemon=True).start()
    print(f"Sim robot on 127.0.0.1:{args.port} ({Path(args.policy).parent.name}/{Path(args.policy).name}, "
          f"{Path(args.robot).name}); Ctrl-C quits", flush=True)
    start, k = time.monotonic(), 0
    try:
        while True:
            k += 1
            time.sleep(max(0.0, start + k * sim.dt - time.monotonic()))
            lines = sim.tick()
            for line in lines:
                try:
                    sim.reply(line)
                except OSError:
                    pass
            if args.truth and k % 10 == 0:
                with open(args.truth + ".tmp", "w") as f:
                    json.dump({"x": sim.x, "y": sim.y, "heading": sim.heading, "enabled": sim.enabled,
                               "target": sim.target, "turn": sim.turn, "integral_rev": float(sim.env.integral[0])}, f)
                os.replace(args.truth + ".tmp", args.truth)
    except KeyboardInterrupt:
        print("\nSim robot stopped.")


if __name__ == "__main__":
    main()
