"""Vectorised balance task on the MuJoCo plant: n robots stepped together.

The policy plays the ESP32's part. Every `policy_dt` it gets what the ESP32
would have (IMU pitch and acceleration, mean wheel rpm, its own last command,
battery voltage, and a leaky integral of wheel rpm the firmware keeps) and
returns a normalised speed command in [-1, 1], sent to the hoverboard as
command * max_cmd. The task is to stay up, stand still and not wobble.

`priv` holds the true state and the robot's parameters, for a critic that is
only used in training (asymmetric actor-critic). The robot never has it.
"""

from dataclasses import dataclass

import numpy as np

from .params import Randomization
from .plant import G, RPM_PER_RAD_S, Plant


@dataclass
class EnvConfig:
    n_envs: int = 256
    physics_dt: float = 0.002
    policy_dt: float = 0.01
    episode_s: float = 20.0
    history: int = 16                # policy steps of sensor history in each observation
    max_cmd: int = 500               # firmware MAX_HOVERBOARD_COMMAND
    max_tilt_deg: float = 35.0       # firmware MAX_TILT_DEG
    action_rate_limit: float = 0.25  # largest command change per policy step
    integral_leak_s: float = 20.0    # wheel-rpm integral forgets over this time
    integral_limit: float = 2.0      # wheel revolutions
    ref_reset: bool = False          # restart the position reference (integral and x0) at the robot on each target change and,
                                     # after a change to 0, every tick until the wheel reads below ref_settle_rpm or ref_settle_s
                                     # has passed, so it holds where it stopped; off = the reference integrates the target forever
    ref_settle_rpm: float = 5.0
    ref_settle_s: float = 1.5
    stop_zero_p: float = 0.0         # training only: when a target change to 0 has ramped down, with this probability zero the
                                     # integral and restart the reward's position reference at the robot (the waypoint page's RL_ZERO)
    x0_leash: bool = False           # keep the reward's position reference within integral_limit wheel turns of the robot, as far
                                     # as the policy's clipped integral can show; off = the reference can run away without bound
    init_pitch_deg: float = 5.0
    init_rate_dps: float = 20.0
    init_speed: float = 0.3          # m/s
    # Reward: penalty = w_vel (v / v_scale)^2 + w_rate pitch_rate^2 + w_dcmd dcmd^2 + w_cmd cmd^2
    reward_form: str = "exp"         # "capped": 1 - min(pen, 1); "exp": exp(-pen); "linear": 1 - pen;
                                     # "alive": 1 - shape_weight * (1 - exp(-pen)), so a step up always earns
                                     # at least 1 - shape_weight
    shape_weight: float = 0.5
    # "l1": 1 - l1_vel min(|v| / 1.5, 1) - l1_rate min(|pitch rate| / 2, 1) - l1_dcmd min(|dcmd| / 0.25, 1):
    # constant pull toward zero over each range, and a step up never earns less than 0.
    l1_vel: float = 0.6
    l1_rate: float = 0.2
    l1_dcmd: float = 0.2
    l1_v_scale: float = 1.5          # m/s at which the l1 speed penalty is full
    l1_rate_scale: float = 2.0       # rad/s at which the l1 pitch-rate penalty is full
    l1_hold: float = 0.0             # weight on the leaky wheel-rotation integral (distance crept)
    l1_hold_scale: float = 1.0       # wheel revolutions at which that penalty is full
    l1_spin: float = 0.0             # weight on wheel spin that does not move the robot (slipping, held, lifted)
    l1_spin_scale: float = 1.0       # m/s of that spin at which the penalty is full
    l1_pos: float = 0.0              # weight on the true distance from where the episode started (drift)
    l1_pos_scale: float = 0.5        # m at which that penalty is full
    # Second, wide-scale copies of the speed and drift penalties (0 = off, old behaviour): the narrow ones are full at
    # 0.25 m/s / 0.3 m in settle_run, so past that a push recovery earns nothing for moving less or ending nearer.
    l1_vel_wide: float = 0.0         # weight on |speed error|, full at l1_v_wide_scale
    l1_v_wide_scale: float = 1.5     # m/s
    l1_pos_wide: float = 0.0         # weight on the distance from the episode start, full at l1_pos_wide_scale
    l1_pos_wide_scale: float = 2.0   # m
    # Stillness when calm (no push, hand hold or sudden change for still_after_s, and lean_slow_s into the episode):
    l1_lean: float = 0.0             # weight on slow lean: |true pitch low-passed over lean_fast_s - low-passed over lean_slow_s|
    l1_lean_scale: float = 0.0175    # rad at which that penalty is full (1 deg)
    lean_fast_s: float = 0.5         # s; removes the fast wobble
    lean_slow_s: float = 10.0        # s; follows the robot's own balance angle (trim, payload, slope)
    l1_sway: float = 0.0             # weight on slow back-and-forth: |position - position low-passed over lean_slow_s|
    l1_sway_scale: float = 0.1       # m at which that penalty is full
    still_after_s: float = 5.0       # s since the last push, hand hold or sudden change before those two count
    # Standing still on a zero target (nothing pressed): counted once the target has been 0 for zero_settle_s
    # and no push or hand hold is acting.
    l1_zero_v: float = 0.0           # weight on |ground speed|
    zero_v_scale: float = 0.05       # m/s at which that penalty is full
    l1_zero_rate: float = 0.0        # weight on |pitch rate|
    zero_rate_scale: float = 0.15    # rad/s at which that penalty is full
    l1_zero_rpm: float = 0.0         # weight on |measured wheel rpm|
    zero_rpm_scale: float = 5.0      # rpm at which that penalty is full
    zero_settle_s: float = 1.0       # s after the target reaches 0 before those count
    push_grace_s: float = 0.0        # s after a push or hand hold ends before those count again (0 = old behaviour)
    gentle_start_frac: float = 0.0   # share of episodes that start near upright and still (initial ranges x 0.1)
    push_shape: bool = False         # random pushes rise and fall over their length, with a hand shake on top
    head: dict = None                # swinging head on top (plant.HEAD_KEYS: scalar or [lo, hi] each); None = none
    dz_comp: float = 0.0             # firmware DZ_COMP: added to every nonzero command sent (the policy's history keeps the command without it)
    l1_normalize: bool = False       # divide the l1 penalties by their total weight when it exceeds 1, so a step never earns below 0
    w_vel: float = 1.0
    v_scale: float = 0.3             # m/s
    w_rate: float = 0.05             # per (rad/s)^2
    w_dcmd: float = 5.0
    w_cmd: float = 0.0
    fall_penalty: float = 50.0
    # Target wheel speed (0 = off: no target, observation and reward as before). With it on, each robot
    # gets a target wheel rpm that steps to a new value every target_hold_min_s..target_hold_max_s:
    # 0 with probability target_zero_frac, else uniform in +-target_rpm_max. The observation gains
    # target/60 at the end; the wheel-rotation integral counts rotation relative to the target, and
    # the speed penalties (w_vel, l1_vel) and l1_pos are taken relative to the target's ground speed.
    target_rpm_max: float = 0.0
    target_zero_frac: float = 0.3
    target_hold_min_s: float = 1.0
    target_hold_max_s: float = 5.0
    target_accel_rpm_s: float = 0.0  # >0: the target moves to each new value at this rate instead of jumping


PRIV_PARAMS = ("body_mass", "com_height", "com_offset", "body_gyration", "flex", "flex_hz",
               "wheel_inertia", "mu", "slope_deg", "coulomb_friction", "back_emf", "current_limit",
               "speed_full_scale_rpm", "speed_kp", "speed_ki_ratio", "cmd_rate_limit", "cmd_lowpass",
               "cmd_deadband", "cmd_latency", "fb_latency", "fb_lag", "imu_latency", "imu_filter",
               "imu_noise_deg", "imu_mount_deg", "imu_accel_tilt", "imu_height")


class BalanceEnv:
    FRAME = 4  # per history step: pitch, acceleration, wheel rpm, last command

    def __init__(self, cfg=EnvConfig(), rand=Randomization(), seed=None, scale=1.0):
        self.cfg = cfg
        self.rand = rand
        self.rng = np.random.default_rng(seed)
        n = cfg.n_envs
        self.substeps = int(round(cfg.policy_dt / cfg.physics_dt))
        self.plant = Plant(n, rand, cfg.physics_dt, self.rng, scale, head=cfg.head)
        self.plant.push_shape = cfg.push_shape
        self.obs_size = self.FRAME * cfg.history + 2 + (1 if cfg.target_rpm_max else 0)
        self.priv_size = 10 + len(PRIV_PARAMS)
        self.hist = np.zeros((n, cfg.history, self.FRAME), dtype=np.float32)
        self.u = np.zeros(n)
        self.integral = np.zeros(n)
        self.target = np.zeros(n)          # target wheel rpm
        self.target_next = np.zeros(n)     # plant time of the next target change
        self.target_goal = np.zeros(n)     # value the target ramps to (target_accel_rpm_s > 0)
        self.stop_zero = np.zeros(n, bool) # stop_zero_p: zero the reference when this robot's target reaches 0
        self.ref_target = np.zeros(n)      # ref_reset: target the last step ended on
        self.settle_left = np.zeros(n, dtype=int)   # ref_reset: ticks the reference keeps following the robot after a stop
        self.lean_fast = np.zeros(n)
        self.lean_slow = np.zeros(n)
        self.x_anchor = np.zeros(n)
        self.last_event_t = np.zeros(n)
        self._change_next = np.zeros(n)
        self.ep_return = np.zeros(n)
        self.ep_len = np.zeros(n, dtype=np.int64)
        self._lo = np.array([getattr(rand, k).lo if hasattr(getattr(rand, k), "lo") else 0.0 for k in PRIV_PARAMS])
        self._hi = np.array([getattr(rand, k).hi if hasattr(getattr(rand, k), "hi") else 1.0 for k in PRIV_PARAMS])
        self.x0 = np.zeros(n)
        self.zero_since = np.zeros(n)      # plant time the target last became 0
        self._reset(np.arange(n))

    @property
    def scale(self):
        return self.plant.scale

    @scale.setter
    def scale(self, value):
        """Randomization width for robots reset from now on (0 nominal, 1 full)."""
        self.plant.scale = float(value)

    def reset(self):
        self._reset(np.arange(self.cfg.n_envs))
        return self._obs()

    def step(self, action):
        c, pl = self.cfg, self.plant
        a = np.clip(np.asarray(action, dtype=float).reshape(-1), -1.0, 1.0)
        u_prev = self.u
        self.u = u_prev + np.clip(a - u_prev, -c.action_rate_limit, c.action_rate_limit)
        cmd = np.trunc(self.u * c.max_cmd)  # normalizedToHoverboard
        if c.dz_comp:
            cmd = np.clip(cmd + c.dz_comp * np.sign(cmd), -c.max_cmd, c.max_cmd)
        pl.advance(cmd, self.substeps)

        rpm = self._wheel_rpm()
        self.integral = np.clip(self.integral * np.exp(-c.policy_dt / c.integral_leak_s)
                                - (rpm - self.target) / 60.0 * c.policy_dt, -c.integral_limit, c.integral_limit)
        target_speed = self.target / RPM_PER_RAD_S * pl.p["wheel_radius"]
        self.x0 += target_speed * c.policy_dt
        if c.target_rpm_max:
            self._change_target(np.nonzero(pl.t >= self.target_next)[0])
            if c.target_accel_rpm_s:
                step = c.target_accel_rpm_s * c.policy_dt
                self.target += np.clip(self.target_goal - self.target, -step, step)
            if c.stop_zero_p:
                hit = self.stop_zero & (self.target == 0.0)
                self.integral = np.where(hit, 0.0, self.integral)
                self.x0 = np.where(hit, pl.qpos[:, 0], self.x0)
                self.stop_zero &= ~hit
        if c.ref_reset:   # same rule as the exported C: compare with the target the last step ended on
            changed = self.target != self.ref_target
            restart = changed | (self.settle_left > 0)
            self.settle_left = np.where(changed, np.where(self.target == 0.0, int(round(c.ref_settle_s / c.policy_dt)), 0),
                                        np.where((self.settle_left > 0) & (np.abs(rpm) >= c.ref_settle_rpm), self.settle_left - 1, 0))
            self.integral = np.where(restart, 0.0, self.integral)
            self.x0 = np.where(restart, pl.qpos[:, 0], self.x0)
            self.ref_target = self.target.copy()
        self.hist[:, :-1] = self.hist[:, 1:]
        self.hist[:, -1] = self._frame(slice(None))

        truth = pl.truth()
        if c.x0_leash:
            reach = c.integral_limit * 2.0 * np.pi * pl.p["wheel_radius"]
            self.x0 = np.clip(self.x0, truth["position"] - reach, truth["position"] + reach)
        terminated = np.abs(truth["pitch"]) > np.radians(c.max_tilt_deg)
        terminated |= ~np.isfinite(truth["pitch"])
        truncated = ~terminated & (pl.t >= c.episode_s - 1e-9)
        still_terms = 0.0
        if c.l1_lean or c.l1_sway:
            self.lean_fast += c.policy_dt / c.lean_fast_s * (truth["pitch"] - self.lean_fast)
            self.lean_slow += c.policy_dt / c.lean_slow_s * (truth["pitch"] - self.lean_slow)
            self.x_anchor += c.policy_dt / c.lean_slow_s * (truth["position"] - self.x_anchor)
            event = (pl.t < pl.push_until) | (pl.t < pl.hand_until) | (pl.change_next != self._change_next)
            self._change_next = pl.change_next.copy()
            self.last_event_t = np.where(event, pl.t, self.last_event_t)
            calm = (pl.t - self.last_event_t >= c.still_after_s) & (pl.t >= c.lean_slow_s)
            still_terms = np.where(calm, c.l1_lean * np.minimum(np.abs(self.lean_fast - self.lean_slow) / c.l1_lean_scale, 1.0)
                                   + c.l1_sway * np.minimum(np.abs(truth["position"] - self.x_anchor) / c.l1_sway_scale, 1.0), 0.0)
        speed_err = truth["speed"] - target_speed
        zero_terms = 0.0
        if c.l1_zero_v or c.l1_zero_rate or c.l1_zero_rpm:
            at_zero = (self.target == 0.0) & (self.target_goal == 0.0)
            self.zero_since = np.where(at_zero, self.zero_since, pl.t)
            quiet = at_zero & (pl.t - self.zero_since >= c.zero_settle_s) & (pl.t >= pl.push_until + c.push_grace_s) & (pl.t >= pl.hand_until + c.push_grace_s)
            zero_terms = np.where(quiet, c.l1_zero_v * np.minimum(np.abs(truth["speed"]) / c.zero_v_scale, 1.0)
                                  + c.l1_zero_rate * np.minimum(np.abs(truth["pitch_rate"]) / c.zero_rate_scale, 1.0)
                                  + c.l1_zero_rpm * np.minimum(np.abs(rpm) / c.zero_rpm_scale, 1.0), 0.0)
        pen = (c.w_vel * (speed_err / c.v_scale) ** 2 + c.w_rate * truth["pitch_rate"] ** 2
               + c.w_dcmd * (self.u - u_prev) ** 2 + c.w_cmd * self.u ** 2)
        if c.reward_form == "capped":
            reward = 1.0 - np.minimum(pen, 1.0)
        elif c.reward_form == "exp":
            reward = np.exp(-pen)
        elif c.reward_form == "alive":
            reward = 1.0 - c.shape_weight * (1.0 - np.exp(-pen))
        elif c.reward_form == "l1":
            l1_norm = max(1.0, c.l1_vel + c.l1_rate + c.l1_dcmd + c.l1_hold + c.l1_spin + c.l1_pos + c.l1_lean + c.l1_sway
                                + c.l1_zero_v + c.l1_zero_rate + c.l1_zero_rpm + c.l1_vel_wide + c.l1_pos_wide) if c.l1_normalize else 1.0
            reward = 1.0 - (c.l1_vel * np.minimum(np.abs(speed_err) / c.l1_v_scale, 1.0)
                            + c.l1_rate * np.minimum(np.abs(truth["pitch_rate"]) / c.l1_rate_scale, 1.0)
                            + c.l1_dcmd * np.minimum(np.abs(self.u - u_prev) / 0.25, 1.0)
                            + c.l1_hold * np.minimum(np.abs(self.integral) / c.l1_hold_scale, 1.0)
                            + c.l1_spin * np.minimum(np.abs(truth["slip"]) / c.l1_spin_scale, 1.0)
                            + c.l1_pos * np.minimum(np.abs(truth["position"] - self.x0) / c.l1_pos_scale, 1.0)
                            + c.l1_vel_wide * np.minimum(np.abs(speed_err) / c.l1_v_wide_scale, 1.0)
                            + c.l1_pos_wide * np.minimum(np.abs(truth["position"] - self.x0) / c.l1_pos_wide_scale, 1.0)
                            + still_terms + zero_terms) / l1_norm
        else:
            reward = 1.0 - pen
        reward = np.where(terminated, -c.fall_penalty, reward)
        self.ep_return += reward
        self.ep_len += 1

        obs = self._obs()
        priv = self._priv(truth)
        info = {}
        done = np.nonzero(terminated | truncated)[0]
        if done.size:
            info = {"done": done, "terminal_obs": obs[done].copy(), "terminal_priv": priv[done].copy(),
                    "fell": terminated[done], "episode_return": self.ep_return[done].copy(),
                    "episode_length": self.ep_len[done].copy()}
            self._reset(done)
            obs[done] = self._obs()[done]
            priv[done] = self._priv(pl.truth())[done]
        self.last_priv = priv
        return obs, reward.astype(np.float32), terminated, truncated, info

    # --- internals -------------------------------------------------------------

    def _reset(self, idx):
        c, rng, m = self.cfg, self.rng, len(idx)
        g = np.where(rng.random(m) < c.gentle_start_frac, 0.1, 1.0) if c.gentle_start_frac > 0 else 1.0
        self.plant.reset(idx,
                         pitch=np.radians(rng.uniform(-1, 1, m) * c.init_pitch_deg * g),
                         rate=np.radians(rng.uniform(-1, 1, m) * c.init_rate_dps * g),
                         speed=rng.uniform(-1, 1, m) * c.init_speed * g)
        self.u[idx] = 0.0
        self.integral[idx] = 0.0
        self.target[idx] = 0.0
        self.target_goal[idx] = 0.0
        self.stop_zero[idx] = False
        self.ref_target[idx] = 0.0
        self.settle_left[idx] = 0
        if c.target_rpm_max:   # drawn only when on, so seeded runs without a target are as before
            self.target_next[idx] = self.plant.t[idx] + rng.uniform(c.target_hold_min_s, c.target_hold_max_s, m)
        self.ep_return[idx] = 0.0
        self.ep_len[idx] = 0
        self.x0[idx] = self.plant.qpos[idx, 0]
        self.zero_since[idx] = self.plant.t[idx]
        if c.l1_lean or c.l1_sway:
            tr = self.plant.truth()
            self.lean_fast[idx] = self.lean_slow[idx] = tr["pitch"][idx]
            self.x_anchor[idx] = tr["position"][idx]
            self.last_event_t[idx] = 0.0
            self._change_next[idx] = self.plant.change_next[idx]
        self.hist[idx] = self._frame(idx)[:, None, :]
        self.last_priv = self._priv(self.plant.truth())

    def _change_target(self, idx):
        c, m = self.cfg, len(idx)
        if not m:
            return
        new = self.rng.uniform(-1, 1, m) * c.target_rpm_max
        new = np.where(self.rng.random(m) < c.target_zero_frac, 0.0, new)
        self.stop_zero[idx] = (new == 0.0) & (self.target[idx] != 0.0) & (self.rng.random(m) < c.stop_zero_p)
        if c.target_accel_rpm_s:
            self.target_goal[idx] = new
        else:
            self.target[idx] = new
        self.target_next[idx] = self.plant.t[idx] + self.rng.uniform(c.target_hold_min_s, c.target_hold_max_s, m)

    def _wheel_rpm(self, idx=slice(None)):
        # Firmware: wheelVelocity is the mean of left and (sign-corrected) right.
        return 0.5 * (self.plant.fb_rpm[0, idx] + self.plant.fb_rpm[1, idx])

    def _frame(self, idx):
        pl = self.plant
        return np.stack([pl.imu_pitch[idx] / 10.0, pl.imu_accel[idx] / G,
                         self._wheel_rpm(idx) / 60.0, self.u[idx]], axis=1)

    def _obs(self):
        pl, c = self.plant, self.cfg
        extra = [(pl.batt_meas - 37.0) / 5.0, self.integral / c.integral_limit]
        if c.target_rpm_max:
            extra.append(self.target / 60.0)
        extra = np.stack(extra, axis=1)
        return np.concatenate([self.hist.reshape(c.n_envs, -1), extra], axis=1).astype(np.float32)

    def _priv(self, truth):
        pl = self.plant
        state = np.stack([truth["pitch"] * 5.0, truth["pitch_rate"], truth["speed"] / 0.3,
                          truth["wheel_rate"] * pl.p["wheel_radius"] / 0.3, truth["flex"] * 20.0,
                          truth["flex_rate"], truth["push"] / 100.0,
                          truth["command_at_motor"] / 500.0, pl.u_rl / 500.0,
                          self.u], axis=1)
        params = np.stack([np.asarray(pl.p[k], dtype=float) for k in PRIV_PARAMS], axis=1)
        params = 2.0 * (params - self._lo) / np.maximum(self._hi - self._lo, 1e-9) - 1.0
        return np.concatenate([state, params], axis=1).astype(np.float32)
