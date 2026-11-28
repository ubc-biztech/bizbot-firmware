#pragma once

#include <stddef.h>
#include <stdint.h>

// Waypoint navigation on the robot: the pure pursuit that tools/drive_ui.py ran on the laptop, moved here so Wi-Fi is
// not in the loop (11-25 logs: command handling stalls 0.5-2 s, so laptop steering and stops landed late and in clumps).
// The page uploads the path once (NAV_CLEAR, NAV_POINT ..., NAV_GO); the balance task calls tick() before every policy
// tick, which dead-reckons the pose and, while navigating, sets the DRIVE target and steer itself.
//
// Pose: x forward and y left of where the robot stood at NAV_ORIGIN, heading counter-clockwise in degrees. Distance is
// the policy's wheel speed (rpm, forward positive) times the wheel circumference, heading the IMU yaw, which goes down
// when the robot turns left (positive steer).
// Steering: the point one lookahead ahead along the path (longer at speed: LOOKAHEAD_TIME_S of travel) becomes a yaw
// rate, 2 v sin(alpha) / distance, capped at what the steer limit allows at that speed (max_steer_slow slow, max_steer
// fast) by slowing down in curves (to turn_rpm at the slowest); a target more than 60 deg off the nose is turned to while
// rolling at turn_rpm. A feedforward plus a PI loop on the measured yaw rate gives the steer.
// Stopping: within slow_m of the stop point the speed tapers to min_rpm; the stop starts stop_lead_m plus the ramp's
// roll before the last waypoint, the target ramps to 0 at STOP_RAMP_RPM_S (never jumps), the policy's integral is zeroed
// at the start and end of the ramp, and once the wheels are still it is judged: within arrive_m = arrived, else it
// creeps at min_rpm straight at the point (backwards if behind), up to MAX_CORRECTIONS times.
// No command at all for LINK_TIMEOUT_MS while navigating: it stops.
namespace nav {

constexpr int MAX_POINTS = 32;           // waypoints after the start point
constexpr uint32_t LINK_TIMEOUT_MS = 3000;
constexpr float MAX_COORD_M = 100.0f;

enum State : uint8_t { IDLE, DRIVING, TURNING, SETTLING, CORRECTING, ARRIVED, STOPPED };
const char* stateName(State s);

enum Param : uint8_t {
    CRUISE_RPM, LOOKAHEAD_M, ARRIVE_M, SLOW_M, MIN_RPM, STOP_LEAD_M, RAMP_RPM_S, TURN_RPM, MAX_TURN_DPS,
    MAX_STEER, MAX_STEER_SLOW, KFF, KP, KI, PARAM_COUNT
};
struct ParamSpec { const char* name; float def, lo, hi; };
extern const ParamSpec PARAMS[PARAM_COUNT];

struct Output {
    bool command = false;        // navigating: targetRpm and steer replace the DRIVE target and steer
    float targetRpm = 0.0f;
    float steer = 0.0f;          // hoverboard steer units, positive = left (as DRIVE)
    bool zeroIntegral = false;   // zero the policy's integral before this tick (RL_ZERO)
};

class Navigator {
public:
    Navigator();

    // Every policy tick while balancing. wheelRpm: the policy's wheel input; yawDeg: IMU yaw; wheelMm: wheel diameter.
    Output tick(uint32_t nowMs, float wheelRpm, float yawDeg, float wheelMm, uint32_t msSinceCommand);

    bool clear();                          // false while navigating
    bool add(float x, float y);            // false when full, invalid or navigating
    bool go(const char** error);           // starts from the current pose
    void stop(const char* reason, State end = STOPPED);
    void balanceOff();                     // balance disabled: stop, and do not integrate across the gap
    bool resetPose();                      // NAV_ORIGIN; false while navigating
    bool setParam(const char* name, float value);
    float param(Param i) const { return p[i]; }
    bool active() const;
    State state() const { return st; }
    int pointCount() const { return nWay; }
    bool popEvent(char* out, size_t n);    // next "NAV ..." text, oldest first

    // Pose and status (for telemetry).
    float x = 0.0f, y = 0.0f, heading = 0.0f;
    float distGoal = 0.0f, target = 0.0f, steerOut = 0.0f, wDes = 0.0f, wMeas = 0.0f, lookX = 0.0f, lookY = 0.0f;
    int passed = 0, corrections = 0;

private:
    float p[PARAM_COUNT];
    State st = IDLE;
    // waypoints as uploaded, and the route at Go: start point + waypoints, with arc length
    float wayX[MAX_POINTS], wayY[MAX_POINTS];
    int nWay = 0;
    float px[MAX_POINTS + 1], py[MAX_POINTS + 1], cum[MAX_POINTS + 1];
    int nPath = 0;
    float total = 0.0f;
    float progressS = 0.0f;
    // odometry
    bool haveYaw = false, haveOdo = false;
    float yawPrev = 0.0f, yawUnwrapped = 0.0f, yawOrigin = 0.0f;
    uint32_t odoMs = 0;
    float rpm = 0.0f, circ = 0.5027f;
    // histories (last ~0.6 s at 100 Hz)
    static constexpr int HIST = 64;
    uint32_t hMs[HIST]; float hHead[HIST]; int hN = 0, hHeadI = 0;
    uint32_t rMs[HIST]; float rRpm[HIST]; int rN = 0, rHeadI = 0;
    // controller
    bool turning = false;
    float integral = 0.0f;
    bool haveControlAt = false;
    uint32_t controlAtMs = 0;
    float cmdRpm = 0.0f, stopRpm = 0.0f;
    uint32_t settleAtMs = 0;
    bool zeroPending = false;
    // events
    static constexpr int EVENTS = 6, EVENT_LEN = 96;
    char events[EVENTS][EVENT_LEN];
    int evHead = 0, evN = 0;

    void event(const char* fmt, ...);
    void odometry(uint32_t nowMs, float wheelRpm, float yawDeg);
    float yawRate() const;
    void pointAt(float s, float& ox, float& oy) const;
    float progress(float s, float rx, float ry, float window) const;
    float steerLimit(float r) const;
    float turnCap(float r) const;
    float steerFor(float wDesired, float dt, float& wMeasured);
    float ramp(float want, float dt);
    float stopRollM(float r) const;
    void beginSettling(uint32_t nowMs, float rpmFrom, const char* fmt, ...);
    bool stillNow(uint32_t nowMs) const;
    void control(uint32_t nowMs, float& outRpm, float& outSteer);
};

}  // namespace nav
