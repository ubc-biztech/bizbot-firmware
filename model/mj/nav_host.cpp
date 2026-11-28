// C API over the robot's own navigator (firmware/src/control/Navigator.cpp), built for the Mac so the sim robot
// (sim_robot.py, via ctypes) runs exactly the code the firmware runs. sim_robot.py compiles it on first use.
#include <stdio.h>
#include <string.h>

#include "../../firmware/src/control/Navigator.h"

static nav::Navigator* g = new nav::Navigator();

extern "C" {

void nav_reset() { delete g; g = new nav::Navigator(); }
int nav_clear() { return g->clear(); }
int nav_add(float x, float y) { return g->add(x, y); }
int nav_count() { return g->pointCount(); }
int nav_go(char* error, int n) {
    const char* e = "";
    const int ok = g->go(&e);
    snprintf(error, n, "%s", e);
    return ok;
}
void nav_stop(const char* reason) { g->stop(reason); }
void nav_balance_off() { g->balanceOff(); }
int nav_origin() { return g->resetPose(); }
int nav_set(const char* name, float value) { return g->setParam(name, value); }
int nav_active() { return g->active(); }
const char* nav_state_name() { return nav::stateName(g->state()); }
// out: command, target rpm, steer, zero integral
void nav_tick(unsigned ms, float wheel, float yaw, float wheel_mm, unsigned since_command, float* out) {
    const nav::Output o = g->tick(ms, wheel, yaw, wheel_mm, since_command);
    out[0] = o.command; out[1] = o.targetRpm; out[2] = o.steer; out[3] = o.zeroIntegral;
}
// out: x y heading target steer dist_goal passed corrections w_des w_meas look_x look_y
void nav_status(float* out) {
    out[0] = g->x; out[1] = g->y; out[2] = g->heading; out[3] = g->target; out[4] = g->steerOut;
    out[5] = g->distGoal; out[6] = g->passed; out[7] = g->corrections; out[8] = g->wDes; out[9] = g->wMeas;
    out[10] = g->lookX; out[11] = g->lookY;
}
int nav_pop_event(char* out, int n) { return g->popEvent(out, n); }

}
