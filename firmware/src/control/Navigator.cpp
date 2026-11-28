#include "Navigator.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

namespace nav {
namespace {

constexpr float PI_F = 3.14159265f;
constexpr float DEG = PI_F / 180.0f;
constexpr float MAX_TARGET_RPM = 150.0f;      // firmware DRIVE limits (config.h)
constexpr float MAX_TURN_COMMAND = 200.0f;
constexpr float ODOMETRY_MAX_DT_S = 0.5f;     // longer gaps are not integrated
constexpr float TURN_IN_PLACE_DEG = 60.0f;    // target further off the nose: slow to turn_rpm and turn toward it ...
constexpr float RESUME_DRIVE_DEG = 40.0f;     // ... until it is within this
constexpr float LOOKAHEAD_TIME_S = 1.5f;      // the lookahead is at least this much travel at the current speed
constexpr float SLOW_STEER_RPM = 20.0f;       // steer limit: max_steer_slow at this wheel speed or slower ...
constexpr float FAST_STEER_RPM = 60.0f;       // ... max_steer from this up (11-24: steer 150 at ~80+ rpm tipped it)
constexpr float STILL_S = 0.5f;               // stopped rolling: over the last STILL_S of wheel readings, ...
constexpr float STILL_MEAN_RPM = 3.0f;        // ... their mean is within this ...
constexpr float STILL_PEAK_RPM = 10.0f;       // ... and none is above this (balancing, the reading jitters 3-7 rpm)
constexpr float SETTLE_MAX_S = 10.0f;         // judge where it stopped after this long at the latest
constexpr int MAX_CORRECTIONS = 3;
constexpr float STOP_RAMP_RPM_S = 10.0f;      // the stop ramps the target to 0 at this rate (11-25 15:27: the jump
                                              // from 15 rpm pitched it forward 4.5 deg in 150 ms and it ran 0.8 m)
constexpr float SPEED_DOWN_FACTOR = 2.0f;     // the commanded speed may fall this many times faster than it rises
constexpr float STEER_WHILE_ROLLING_RPM = 5.0f;   // settling: keep it pointed at the point above this wheel speed
constexpr float JUMP_COST = 0.3f;             // path progress: metres of distance one metre of skipping ahead costs

float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
float wrapDeg(float a) {
    a = fmodf(a + 180.0f, 360.0f);
    if (a < 0.0f) a += 360.0f;
    return a - 180.0f;
}

}  // namespace

// name, default, min, max: as the page's PARAMS
const ParamSpec PARAMS[PARAM_COUNT] = {
    {"cruise_rpm", 40.0f, 0.0f, MAX_TARGET_RPM},
    {"lookahead_m", 0.6f, 0.2f, 3.0f},
    {"arrive_m", 0.15f, 0.05f, 1.0f},
    {"slow_m", 1.0f, 0.0f, 3.0f},
    {"min_rpm", 15.0f, 0.0f, 60.0f},
    {"stop_lead_m", 0.08f, 0.0f, 0.6f},
    {"ramp_rpm_s", 25.0f, 5.0f, 300.0f},
    {"turn_rpm", 15.0f, 0.0f, 60.0f},
    {"max_turn_dps", 45.0f, 5.0f, 90.0f},
    {"max_steer", 60.0f, 0.0f, MAX_TURN_COMMAND},
    {"max_steer_slow", 120.0f, 0.0f, MAX_TURN_COMMAND},
    {"kff", 3.0f, 0.0f, 20.0f},
    {"kp", 1.0f, 0.0f, 20.0f},
    {"ki", 0.5f, 0.0f, 20.0f},
};

const char* stateName(State s) {
    switch (s) {
        case DRIVING: return "driving";
        case TURNING: return "turning";
        case SETTLING: return "settling";
        case CORRECTING: return "correcting";
        case ARRIVED: return "arrived";
        case STOPPED: return "stopped";
        default: return "idle";
    }
}

Navigator::Navigator() {
    for (int i = 0; i < PARAM_COUNT; ++i) p[i] = PARAMS[i].def;
}

bool Navigator::active() const {
    return st == DRIVING || st == TURNING || st == SETTLING || st == CORRECTING;
}

void Navigator::event(const char* fmt, ...) {
    char* slot = events[(evHead + evN) % EVENTS];
    if (evN == EVENTS) {   // full: drop the oldest
        evHead = (evHead + 1) % EVENTS;
        --evN;
        slot = events[(evHead + evN) % EVENTS];
    }
    va_list args;
    va_start(args, fmt);
    vsnprintf(slot, EVENT_LEN, fmt, args);
    va_end(args);
    ++evN;
}

bool Navigator::popEvent(char* out, size_t n) {
    if (!evN) return false;
    snprintf(out, n, "%s", events[evHead]);
    evHead = (evHead + 1) % EVENTS;
    --evN;
    return true;
}

bool Navigator::clear() {
    if (active()) return false;
    nWay = 0;
    return true;
}

bool Navigator::add(float wx, float wy) {
    if (active() || nWay >= MAX_POINTS || !isfinite(wx) || !isfinite(wy) ||
        fabsf(wx) > MAX_COORD_M || fabsf(wy) > MAX_COORD_M) return false;
    wayX[nWay] = wx;
    wayY[nWay] = wy;
    ++nWay;
    return true;
}

bool Navigator::setParam(const char* name, float value) {
    for (int i = 0; i < PARAM_COUNT; ++i) {
        if (strcmp(name, PARAMS[i].name) == 0) {
            if (!isfinite(value) || value < PARAMS[i].lo || value > PARAMS[i].hi) return false;
            p[i] = value;
            return true;
        }
    }
    return false;
}

bool Navigator::resetPose() {
    if (active()) return false;
    x = y = heading = 0.0f;
    yawOrigin = yawUnwrapped;
    hN = 0;
    if (st == ARRIVED || st == STOPPED) st = IDLE;
    event("origin set at the robot");
    return true;
}

bool Navigator::go(const char** error) {
    if (active()) { *error = "NAV_ACTIVE"; return false; }
    if (!nWay) { *error = "NO_WAYPOINTS"; return false; }
    if (!haveOdo) { *error = "NO_POSE"; return false; }
    px[0] = x; py[0] = y; cum[0] = 0.0f;
    for (int i = 0; i < nWay; ++i) {
        px[i + 1] = wayX[i];
        py[i + 1] = wayY[i];
        cum[i + 1] = cum[i] + hypotf(px[i + 1] - px[i], py[i + 1] - py[i]);
    }
    nPath = nWay + 1;
    total = cum[nPath - 1];
    progressS = 0.0f;
    passed = corrections = 0;
    turning = false;
    integral = 0.0f;
    haveControlAt = false;
    cmdRpm = stopRpm = 0.0f;
    st = DRIVING;
    zeroPending = true;   // start from what it owes now: nothing
    event("started: %d waypoints from x %.2f y %.2f heading %.0f", nWay, x, y, heading);
    return true;
}

void Navigator::stop(const char* reason, State end) {
    if (!active()) return;
    st = end;
    turning = false;
    integral = 0.0f;
    cmdRpm = stopRpm = 0.0f;
    zeroPending = true;   // stop means stop here, not after driving out what it owes
    event("%s: %s", stateName(end), reason);
}

void Navigator::balanceOff() {
    stop("balance disabled");
    haveOdo = false;   // the next tick starts integrating afresh (pose kept)
}

// ---- odometry ---------------------------------------------------------------------------------------------------

void Navigator::odometry(uint32_t nowMs, float wheelRpm, float yawDeg) {
    if (!isfinite(yawDeg) || !isfinite(wheelRpm)) return;
    if (!haveYaw) {
        yawUnwrapped = yawDeg;
        yawOrigin = yawDeg;
        haveYaw = true;
    } else {
        yawUnwrapped += wrapDeg(yawDeg - yawPrev);
    }
    yawPrev = yawDeg;
    const float h = -(yawUnwrapped - yawOrigin);   // yaw goes down turning left
    rpm = wheelRpm;
    if (haveOdo) {
        const float dt = (nowMs - odoMs) * 0.001f;
        if (dt > 0.0f && dt <= ODOMETRY_MAX_DT_S) {
            const float v = rpm / 60.0f * circ;    // the latest reading, as the page integrated it
            const float mid = 0.5f * (h + heading) * DEG;
            x += v * cosf(mid) * dt;
            y += v * sinf(mid) * dt;
        }
    }
    odoMs = nowMs;
    haveOdo = true;
    heading = h;
    hMs[(hHeadI + hN) % HIST] = nowMs; hHead[(hHeadI + hN) % HIST] = h;
    if (hN < HIST) ++hN; else hHeadI = (hHeadI + 1) % HIST;
    while (hN && nowMs - hMs[hHeadI] > 500) { hHeadI = (hHeadI + 1) % HIST; --hN; }
    rMs[(rHeadI + rN) % HIST] = nowMs; rRpm[(rHeadI + rN) % HIST] = wheelRpm;
    if (rN < HIST) ++rN; else rHeadI = (rHeadI + 1) % HIST;
    while (rN && nowMs - rMs[rHeadI] > static_cast<uint32_t>(STILL_S * 1000.0f)) { rHeadI = (rHeadI + 1) % HIST; --rN; }
}

float Navigator::yawRate() const {
    // deg/s counter-clockwise over the last 0.3 s of IMU yaw (it moves in 0.1 deg steps)
    if (hN < 2) return 0.0f;
    const int last = (hHeadI + hN - 1) % HIST;
    const uint32_t t1 = hMs[last];
    for (int k = 0; k < hN; ++k) {
        const int i = (hHeadI + k) % HIST;
        if (t1 - hMs[i] <= 300) {
            const float span = (t1 - hMs[i]) * 0.001f;
            return span >= 0.1f ? (hHead[last] - hHead[i]) / span : 0.0f;
        }
    }
    return 0.0f;
}

bool Navigator::stillNow(uint32_t nowMs) const {
    if (stopRpm != 0.0f || (nowMs - settleAtMs) * 0.001f < STILL_S || rN < static_cast<int>(0.6f * STILL_S / 0.01f)) return false;
    float sum = 0.0f, peak = 0.0f;
    for (int k = 0; k < rN; ++k) {
        const float r = rRpm[(rHeadI + k) % HIST];
        sum += r;
        peak = fmaxf(peak, fabsf(r));
    }
    return fabsf(sum / rN) <= STILL_MEAN_RPM && peak <= STILL_PEAK_RPM;
}

// ---- route --------------------------------------------------------------------------------------------------------

void Navigator::pointAt(float s, float& ox, float& oy) const {
    s = clampf(s, 0.0f, total);
    for (int i = 0; i < nPath - 1; ++i) {
        if (s <= cum[i + 1] || i == nPath - 2) {
            const float len = cum[i + 1] - cum[i];
            const float f = len == 0.0f ? 0.0f : (s - cum[i]) / len;
            ox = px[i] + f * (px[i + 1] - px[i]);
            oy = py[i] + f * (py[i + 1] - py[i]);
            return;
        }
    }
    ox = px[nPath - 1];
    oy = py[nPath - 1];
}

float Navigator::progress(float s, float rx, float ry, float window) const {
    // the path point nearest the robot between s - 0.1 m and s + window, charging JUMP_COST per metre skipped so a
    // path that doubles back is not cut short; never moves back
    const float lo = s - 0.1f, hi = s + window;
    bool found = false;
    float best = 0.0f, bestS = s;
    for (int i = 0; i < nPath - 1; ++i) {
        const float a = cum[i], b = cum[i + 1];
        if (b < lo || a > hi) continue;
        const float dx = px[i + 1] - px[i], dy = py[i + 1] - py[i], len = b - a;
        float t = 0.0f;
        if (len != 0.0f) {
            t = ((rx - px[i]) * dx + (ry - py[i]) * dy) / (len * len);
            t = fmaxf(fmaxf(0.0f, (lo - a) / len), fminf(fminf(1.0f, (hi - a) / len), t));
        }
        const float sp = a + t * len;
        const float cost = hypotf(px[i] + t * dx - rx, py[i] + t * dy - ry) + JUMP_COST * fmaxf(0.0f, sp - s);
        if (!found || cost < best) { found = true; best = cost; bestS = sp; }
    }
    return fmaxf(s, bestS);
}

// ---- steering and speed -----------------------------------------------------------------------------------------

float Navigator::steerLimit(float r) const {
    const float f = clampf((fabsf(r) - SLOW_STEER_RPM) / (FAST_STEER_RPM - SLOW_STEER_RPM), 0.0f, 1.0f);
    return fminf(MAX_TURN_COMMAND, p[MAX_STEER_SLOW] + (p[MAX_STEER] - p[MAX_STEER_SLOW]) * f);
}

float Navigator::turnCap(float r) const {
    float cap = p[MAX_TURN_DPS];
    if (p[KFF] > 0.0f) cap = fminf(cap, steerLimit(r) / p[KFF]);
    return fmaxf(cap, 1.0f);
}

float Navigator::steerFor(float wDesired, float dt, float& wMeasured) {
    wMeasured = yawRate();
    const float error = wDesired - wMeasured;
    const float limit = steerLimit(rpm);
    const float unclamped = p[KFF] * wDesired + p[KP] * error + p[KI] * integral;
    if (p[KI] > 0.0f && !(fabsf(unclamped) >= limit && unclamped * error > 0.0f)) {   // no windup at the limit
        integral = clampf(integral + error * dt, -limit / p[KI], limit / p[KI]);
    }
    const float s = p[KFF] * wDesired + p[KP] * error + p[KI] * integral;
    return clampf(s, -limit, limit);
}

float Navigator::ramp(float want, float dt) {
    // up no faster than ramp_rpm_s (about what the policy can follow), down SPEED_DOWN_FACTOR times faster
    const float up = p[RAMP_RPM_S] * dt;
    cmdRpm += fmaxf(-SPEED_DOWN_FACTOR * up, fminf(up, want - cmdRpm));
    return cmdRpm;
}

float Navigator::stopRollM(float r) const {
    return r * r / (2.0f * STOP_RAMP_RPM_S) / 60.0f * circ;
}

void Navigator::beginSettling(uint32_t nowMs, float rpmFrom, const char* fmt, ...) {
    st = SETTLING;
    settleAtMs = nowMs;
    cmdRpm = 0.0f;
    integral = 0.0f;
    stopRpm = rpmFrom;     // ramps to 0; the integral is zeroed now and again when it gets there
    zeroPending = true;
    char why[64];
    va_list args;
    va_start(args, fmt);
    vsnprintf(why, sizeof(why), fmt, args);
    va_end(args);
    event("STOP %s; settling", why);
}

// ---- one navigation step ------------------------------------------------------------------------------------------

void Navigator::control(uint32_t nowMs, float& outRpm, float& outSteer) {
    outRpm = outSteer = 0.0f;
    const float dt = haveControlAt ? fminf((nowMs - controlAtMs) * 0.001f, 0.3f) : 0.0f;
    haveControlAt = true;
    controlAtMs = nowMs;
    const float gx = px[nPath - 1], gy = py[nPath - 1];
    distGoal = hypotf(gx - x, gy - y);
    wDes = wMeas = 0.0f;
    lookX = gx; lookY = gy;
    bool finish = false;
    State finishState = STOPPED;
    char finishWhy[72] = "";

    if (st == SETTLING) {
        if (stopRpm != 0.0f) {
            stopRpm = copysignf(fmaxf(0.0f, fabsf(stopRpm) - STOP_RAMP_RPM_S * dt), stopRpm);
            outRpm = stopRpm;
            if (stopRpm == 0.0f) zeroPending = true;
        }
        const bool rolledOut = stillNow(nowMs) || (nowMs - settleAtMs) * 0.001f > SETTLE_MAX_S;
        if (!rolledOut && fabsf(rpm) > STEER_WHILE_ROLLING_RPM && distGoal > p[ARRIVE_M]) {
            const float alpha = wrapDeg(atan2f(gy - y, gx - x) / DEG - heading);
            const float a = rpm < 0.0f ? wrapDeg(alpha - 180.0f) : alpha;   // off the end that leads
            if (fabsf(a) < 90.0f) {   // keep it pointed at the point while it rolls
                const float v = fabsf(rpm) / 60.0f * circ;
                const float cap = turnCap(rpm);
                wDes = clampf(2.0f * v * sinf(a * DEG) / fmaxf(distGoal, 0.1f) / DEG, -cap, cap);
                outSteer = steerFor(wDes, dt, wMeas);
            }
        }
        if (rolledOut) {
            if (distGoal <= p[ARRIVE_M]) {
                finish = true; finishState = ARRIVED;
                snprintf(finishWhy, sizeof(finishWhy), "stopped %.2f m from the last waypoint", distGoal);
            } else if (corrections >= MAX_CORRECTIONS) {
                finish = true; finishState = STOPPED;
                snprintf(finishWhy, sizeof(finishWhy), "ended %.2f m from the last waypoint after %d corrections",
                         distGoal, corrections);
            } else {
                ++corrections;
                st = CORRECTING;
                integral = 0.0f;
                cmdRpm = 0.0f;
                event("correction %d: %.2f m off", corrections, distGoal);
            }
        }
    } else if (st == CORRECTING) {
        const float alpha = wrapDeg(atan2f(gy - y, gx - x) / DEG - heading);
        const bool backwards = fabsf(alpha) > 90.0f;
        const float a = backwards ? wrapDeg(alpha - 180.0f) : alpha;   // the point off the end that leads
        if (distGoal - stopRollM(cmdRpm) <= p[STOP_LEAD_M] || distGoal <= p[ARRIVE_M] * 0.5f) {
            const float from = backwards ? -cmdRpm : cmdRpm;
            beginSettling(nowMs, from, "correcting %.2f m from the point", distGoal);
            outRpm = stopRpm;   // the ramp starts from here: no one-tick 0 before it
        } else {
            const float speed = ramp(p[MIN_RPM], dt);
            const float v = fmaxf(speed, fabsf(rpm)) / 60.0f * circ;
            const float cap = turnCap(fmaxf(speed, fabsf(rpm)));
            wDes = clampf(2.0f * v * sinf(a * DEG) / fmaxf(distGoal, 0.1f) / DEG, -cap, cap);
            outSteer = steerFor(wDes, dt, wMeas);
            outRpm = backwards ? -speed : speed;
        }
    } else {   // driving / turning
        const float window = fmaxf(2.0f * p[LOOKAHEAD_M], 0.5f);
        progressS = progress(progressS, x, y, window);
        while (passed < nPath - 2 && progressS >= cum[passed + 1]) {
            ++passed;
            event("passed waypoint %d", passed);
        }
        const float remaining = fmaxf(0.0f, total - progressS);
        const bool lastLeg = progressS >= cum[nPath - 2];
        if (lastLeg && fminf(remaining, distGoal) - stopRollM(cmdRpm) <= p[STOP_LEAD_M]) {
            beginSettling(nowMs, cmdRpm, "%.2f m before the last waypoint", distGoal);
            outRpm = stopRpm;   // the ramp starts from here: no one-tick 0 before it
        } else {
            float want = p[CRUISE_RPM];
            if (p[SLOW_M] > 0.0f && want > p[MIN_RPM]) {   // taper to min_rpm at the stop point
                const float f = clampf((remaining - p[STOP_LEAD_M]) / p[SLOW_M], 0.0f, 1.0f);
                want = fminf(want, p[MIN_RPM] + (want - p[MIN_RPM]) * f);
            }
            const float vPlan = want / 60.0f * circ;
            const float rpmNow = fmaxf(cmdRpm, fabsf(rpm));   // look ahead for the speed it has, not the cruise
            float lx, ly;
            pointAt(progressS + fmaxf(p[LOOKAHEAD_M], rpmNow / 60.0f * circ * LOOKAHEAD_TIME_S), lx, ly);
            lookX = lx; lookY = ly;
            const float ld = fmaxf(hypotf(lx - x, ly - y), 0.1f);
            const float alpha = wrapDeg(atan2f(ly - y, lx - x) / DEG - heading);
            const bool wasTurning = turning;
            if (turning && fabsf(alpha) < RESUME_DRIVE_DEG) turning = false;
            else if (!turning && fabsf(alpha) > TURN_IN_PLACE_DEG) turning = true;
            if (turning != wasTurning) {
                integral = 0.0f;
                event("%s (alpha %.0f deg)", turning ? "turning toward the path" : "driving", alpha);
            }
            st = turning ? TURNING : DRIVING;
            if (turning) {   // roll slowly while turning: in place it sticks and slips
                want = fminf(p[TURN_RPM], want);
            } else {   // slow down until the curve fits the turn rate it can do at that speed (not below turn_rpm)
                const float wReq = 2.0f * vPlan * sinf(alpha * DEG) / ld / DEG;
                const float capPlan = turnCap(want);
                if (fabsf(wReq) > capPlan) want = fmaxf(fminf(p[TURN_RPM], want), want * capPlan / fabsf(wReq));
            }
            const float maxTurn = turnCap(fmaxf(cmdRpm, fabsf(rpm)));
            const float speed = ramp(want, dt);
            const float v = fmaxf(speed, fabsf(rpm)) / 60.0f * circ;   // turn for how fast it really goes
            wDes = turning ? copysignf(maxTurn, alpha)
                           : clampf(2.0f * v * sinf(alpha * DEG) / ld / DEG, -maxTurn, maxTurn);
            outSteer = steerFor(wDes, dt, wMeas);
            outRpm = clampf(speed, 0.0f, MAX_TARGET_RPM);
        }
    }
    if (finish) {
        stop(finishWhy, finishState);
        outRpm = outSteer = 0.0f;
    }
}

Output Navigator::tick(uint32_t nowMs, float wheelRpm, float yawDeg, float wheelMm, uint32_t msSinceCommand) {
    if (isfinite(wheelMm) && wheelMm >= 50.0f && wheelMm <= 500.0f) circ = PI_F * wheelMm / 1000.0f;
    odometry(nowMs, wheelRpm, yawDeg);
    Output out;
    if (active() && msSinceCommand > LINK_TIMEOUT_MS) stop("link lost: no command for 3 s");
    if (active()) {
        float r, s;
        control(nowMs, r, s);
        out.command = active() || st == ARRIVED || st == STOPPED;
        out.targetRpm = clampf(r, -MAX_TARGET_RPM, MAX_TARGET_RPM);
        out.steer = clampf(s, -MAX_TURN_COMMAND, MAX_TURN_COMMAND);
    }
    target = out.targetRpm;
    steerOut = out.steer;
    if (!active()) { wDes = 0.0f; wMeas = yawRate(); }
    out.zeroIntegral = zeroPending;
    zeroPending = false;
    return out;
}

}  // namespace nav
