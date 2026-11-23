/*
 * BizBot ESP32 firmware — balance control over hoverboard UART.
 *
 * Wiring (Right Sideboard connector = USART3, 5V tolerant):
 *   Mainboard PB10 (TX,  blue)  -> ESP32 RX  (HOVER_RX_PIN)
 *   Mainboard PB11 (RX,  green) -> ESP32 TX  (HOVER_TX_PIN)
 *   Mainboard GND (black)       -> ESP32 GND
 *   Mainboard 15V (red)         -> DO NOT CONNECT
 */

#include <Arduino.h>
#include <string.h>
#include <WiFi.h>
#include <lwip/sockets.h>

#include "comms/CommandParser.h"
#include "hal/ServoControl.h"
#include "config.h"
#include "control/BalanceController.h"
#include "control/AccelerationFeedback.h"
#include "control/VelocityControl.h"
#include "control/VelocityEstimator.h"
#include "hal/Imu.h"
#include "hal/OffsetStorage.h"
#include "robot/RobotState.h"
#include "control/bizbot_policy.h"

HardwareSerial& HoverSerial = Serial2;
HardwareSerial& DebugSerial = Serial;

RobotState robotState;
CommandParser usbCommandParser;
CommandParser wifiCommandParser;
Imu imu;
VelocityEstimator velocityEstimator;
BalanceController balanceController(
    BALANCE_KP,
    BALANCE_KI,
    BALANCE_KD
);
WiFiServer wifiControlServer(WIFI_CONTROL_PORT);
WiFiClient wifiControlClient;

// Scheduling: the balance task (IMU, hoverboard, policy, motor command) runs every 5 ms at high
// priority; loop() handles Wi-Fi/USB commands and then servos at the lowest priority. stateLock
// guards everything both touch. Nothing that can block (a Wi-Fi write) runs while holding it.
SemaphoreHandle_t stateLock = nullptr;
// Socket of the Wi-Fi controller for non-blocking log lines, -1 when none. Set by loop() under
// stateLock; the balance task never touches wifiControlClient itself.
volatile int logFd = -1;

// Command replies are collected here under the lock and sent after it is released.
struct ReplyBuffer : public Print {
    uint8_t buf[1024];
    size_t n = 0;
    size_t write(uint8_t c) override {
        if (n >= sizeof(buf)) return 0;
        buf[n++] = c;
        return 1;
    }
    size_t write(const uint8_t* b, size_t len) override {
        size_t k = 0;
        while (k < len && n < sizeof(buf)) buf[n++] = b[k++];
        return k;
    }
};

// One log line, never blocking: to the Wi-Fi controller if there is one, else USB if it has room.
void logLine(const char* line, int n) {
    if (n <= 0) return;
    const int fd = logFd;
    if (fd >= 0) {
        send(fd, line, n, MSG_DONTWAIT);
    } else if (DebugSerial.availableForWrite() >= n) {
        DebugSerial.write(reinterpret_cast<const uint8_t*>(line), n);
    }
}

typedef struct {
    uint16_t start;
    int16_t steer;
    int16_t speed;
    uint16_t checksum;
} SerialCommand;

typedef struct {
    uint16_t start;
    int16_t cmd1;
    int16_t cmd2;
    int16_t speedR_meas;
    int16_t speedL_meas;
    int16_t batVoltage;
    int16_t boardTemp;
    uint16_t cmdLed;
    uint16_t checksum;
} SerialFeedback;

SerialCommand Command;
SerialFeedback Feedback;
SerialFeedback NewFeedback;

bool latchedImuFault = false;
bool wasEnabled = false;
bool wifiControlReady = false;
bool wifiControlWasConnected = false;

// RL policy (fit_tgt_E, takes a target wheel speed) drives instead of the PID. The PID still
// runs and its command is logged. DRIVE sets the target and a steer added to the PID's.
// Policy runs every 2nd 5 ms tick (its 10 ms period); DZ_COMP 20 is added to every nonzero
// command, as in training. One line per policy run, never blocking:
//   RL <ms> <pitch_deg> <accel_fwd> <wheel_rpm> <battery_v> <pid_cmd> <rl_cmd> <us>
constexpr float RL_DRIVE_SIGN = -BALANCE_MOTOR_SIGN;
constexpr int16_t RL_DZ_COMP = 20;
// Scales the wheel creep the policy's integral input sees (1 = as trained); 0.75 from the sim; 1.2 tried on the robot.
constexpr float RL_CREEP_GAIN = 1.0f;
// Subtracted from the pitch the RL policy sees: the robot creeps while reading +1.1 deg (log 2026-11-22 10:43).
constexpr float RL_PITCH_TRIM_DEG = 1.1f;
// Subtracted from the forward accel the RL policy sees: standing balanced, the IMU reads gravity through its
// ~1.9 deg tilt, +0.33 m/s^2 (+0.30..+0.43 in all 7 logs of 2026-11-22), and the policy drives forward on it.
// The RL log line still prints the raw reading.
constexpr float RL_ACCEL_TRIM_MPS2 = 0.33f;
BizbotPolicyState rlState;
int rlTickPhase = 0;
int16_t rlAppliedCmd = 0;
int16_t rlCmdHeld = 0;

void onEnabled() {
    bizbot_policy_reset(&rlState);
    rlTickPhase = 0;
    rlAppliedCmd = 0;
    rlCmdHeld = 0;
    balanceController.reset();
    robotState.velIntegral = 0.0f;
    robotState.targetPitchDeg = 0.0f;
    latchedImuFault = false;
    robotState.targetLinear = 0.0f;
    robotState.targetAngular = 0.0f;
    robotState.targetRpm = 0.0f;
    robotState.turnCommand = 0.0f;
}

void Send(int16_t steer, int16_t speed) {
    Command.start = START_FRAME;
    Command.steer = steer;
    Command.speed = speed;
    Command.checksum =
        static_cast<uint16_t>(Command.start ^ Command.steer ^ Command.speed);
    HoverSerial.write(reinterpret_cast<uint8_t*>(&Command), sizeof(Command));
}

void disableRobot() {
    robotState.enabled = false;
    robotState.velIntegral = 0.0f;
    robotState.targetPitchDeg = 0.0f;
    robotState.targetLinear = 0.0f;
    robotState.targetAngular = 0.0f;
    robotState.targetRpm = 0.0f;
    robotState.turnCommand = 0.0f;
    wasEnabled = false;

    balanceController.reset();
    Send(0, 0);
}

// Diagnostics (DX log line): hoverboard frames with a good / bad checksum, and when the last good one arrived.
uint32_t fbGood = 0;
uint32_t fbBad = 0;
uint32_t lastFeedbackUs = 0;

void Receive() {
    static uint8_t idx = 0;
    static uint8_t prev = 0;
    static uint8_t* p = reinterpret_cast<uint8_t*>(&NewFeedback);

    while (HoverSerial.available()) {
        const uint8_t in = HoverSerial.read();
        const uint16_t frame = (static_cast<uint16_t>(in) << 8) | prev;

        if (frame == START_FRAME) {
            p = reinterpret_cast<uint8_t*>(&NewFeedback);
            *p++ = prev;
            *p++ = in;
            idx = 2;
        } else if (idx >= 2 && idx < sizeof(SerialFeedback)) {
            *p++ = in;
            idx++;
        }

        if (idx == sizeof(SerialFeedback)) {
            const uint16_t checksum = static_cast<uint16_t>(
                NewFeedback.start ^ NewFeedback.cmd1 ^ NewFeedback.cmd2 ^
                NewFeedback.speedR_meas ^ NewFeedback.speedL_meas ^
                NewFeedback.batVoltage ^ NewFeedback.boardTemp ^
                NewFeedback.cmdLed);

            if (
                NewFeedback.start == START_FRAME &&
                checksum == NewFeedback.checksum
            ) {
                Feedback = NewFeedback;

                robotState.batteryVoltage =
                    Feedback.batVoltage / 100.0f;
                robotState.leftWheelSpeed =
                    static_cast<float>(Feedback.speedL_meas);
                robotState.rightWheelSpeed =
                    static_cast<float>(Feedback.speedR_meas);
                robotState.wheelVelocity = 0.5f * (
                    robotState.leftWheelSpeed +
                    WHEEL_RIGHT_SIGN * robotState.rightWheelSpeed);
                robotState.lastMotorFeedbackMs = millis();
                lastFeedbackUs = micros();
                ++fbGood;
            } else {
                ++fbBad;
            }

            idx = 0;
        }

        prev = in;
    }
}

int16_t normalizedToHoverboard(float value) {
    value = constrain(value, -1.0f, 1.0f);
    return static_cast<int16_t>(value * MAX_HOVERBOARD_COMMAND);
}

bool commandTimedOut() {
    return millis() - robotState.lastCommandMs > COMMAND_TIMEOUT_MS;
}

bool tiltLimitExceeded() {
    return fabsf(robotState.pitchDeg) > MAX_TILT_DEG;
}

void stopRobot(const char* reason) {
    velocityEstimator.reset();
    disableRobot();

    DebugSerial.print("FAULT ");
    DebugSerial.println(reason);
    char line[48];
    const int n = snprintf(line, sizeof(line), "FAULT %s\n", reason);
    const int fd = logFd;
    if (n > 0 && n < static_cast<int>(sizeof(line)) && fd >= 0) {
        send(fd, line, n, MSG_DONTWAIT);
    }
}

// Link lost or a new controller: stop driving but keep balancing in place.
void holdInPlace() {
    robotState.targetLinear = 0.0f;
    robotState.targetAngular = 0.0f;
    robotState.targetRpm = 0.0f;
    robotState.turnCommand = 0.0f;
}

// Outer loop: wheel RPM -> target pitch. Losing feedback returns the target
// to neutral without disabling the inner balance loop.
float velocityLoop(float dtSeconds) {
    const bool active = robotState.velKp > 0.0f || robotState.velKi > 0.0f;
    if (!active) {
        robotState.velIntegral = 0.0f;
        return robotState.targetLinear * MAX_LEAN_DEG;
    }

    const bool fresh = robotState.lastMotorFeedbackMs != 0 &&
        millis() - robotState.lastMotorFeedbackMs <= WHEEL_FEEDBACK_STALE_MS;
    if (!fresh) {
        robotState.velIntegral = 0.0f;
        return velocityNeutral(robotState.targetPitchDeg,
            WHEEL_STALE_RETURN_DEG_PER_SEC * dtSeconds);
    }

    const float vTarget = robotState.targetLinear * MAX_WHEEL_RPM;
    const float vErr = vTarget - robotState.fusedVelocity;

    return robotState.velSign * velocityPI(vErr, robotState.velKp,
        robotState.velKi, dtSeconds, MAX_VEL_LEAN_DEG, robotState.velIntegral);
}

void startWifiControl() {
    WiFi.mode(WIFI_AP);

    if (!WiFi.softAP(WIFI_AP_SSID, WIFI_AP_PASSWORD)) {
        DebugSerial.println("FAULT WIFI_AP");
        return;
    }

    wifiControlServer.begin();
    wifiControlServer.setNoDelay(true);
    wifiControlReady = true;

    DebugSerial.print("WiFi AP: ");
    DebugSerial.println(WIFI_AP_SSID);
    DebugSerial.print("WiFi control: ");
    DebugSerial.print(WiFi.softAPIP());
    DebugSerial.print(":");
    DebugSerial.println(WIFI_CONTROL_PORT);
}

void discardUsbCommands() {
    while (DebugSerial.available() > 0) {
        DebugSerial.read();
    }
}

void updateCommandInput() {
    ReplyBuffer reply;
    bool replyToWifi = false;
    xSemaphoreTake(stateLock, portMAX_DELAY);

    bool wifiConnected =
        wifiControlClient && wifiControlClient.connected();

    if (!wifiConnected && wifiControlWasConnected) {
        logFd = -1;
        wifiControlClient.stop();
        holdInPlace();   // keeps balancing; disables after LINK_LOST_DISABLE_MS without a command
        DebugSerial.println("WiFi controller disconnected; USB control restored");
    }

    // A new connection always takes over: if the laptop dropped off Wi-Fi without closing,
    // the old connection still reads as connected and would otherwise lock everyone out.
    if (wifiControlReady) {
        WiFiClient candidate = wifiControlServer.available();

        if (candidate) {
            if (wifiConnected) {
                logFd = -1;
                wifiControlClient.stop();
                DebugSerial.println("WiFi controller replaced by a new connection");
            }
            wifiCommandParser.reset();
            holdInPlace();   // a reconnecting laptop takes over a balancing robot without dropping it
            wifiControlClient = candidate;
            wifiControlClient.setNoDelay(true);
            wifiConnected = true;
            logFd = wifiControlClient.fd();

            DebugSerial.print("WiFi controller connected: ");
            DebugSerial.println(wifiControlClient.remoteIP());
        }
    }

    wifiControlWasConnected = wifiConnected;

    if (wifiConnected) {
        // Wi-Fi owns control while connected. Do not queue stale USB commands.
        discardUsbCommands();
        wifiCommandParser.update(wifiControlClient, reply, robotState);
        replyToWifi = true;
    } else {
        usbCommandParser.update(DebugSerial, reply, robotState);
    }

    xSemaphoreGive(stateLock);

    // Sending may block (the Wi-Fi library waits for buffer space); only this task waits.
    if (reply.n > 0) {
        if (replyToWifi) {
            wifiControlClient.write(reply.buf, reply.n);
        } else {
            DebugSerial.write(reply.buf, reply.n);
        }
    }
}

// Raw wheel command for the MOTOR_TEST link check. Returns true while it
// owns the motor output. Never runs while enabled.
bool runMotorTest() {
    if (robotState.enabled || robotState.motorTestUntilMs == 0) {
        return false;
    }
    if (static_cast<long>(millis() - robotState.motorTestUntilMs) >= 0) {
        robotState.motorTestUntilMs = 0;
        robotState.motorTestCmd = 0;
        Send(0, 0);
        return false;
    }
    Send(0, robotState.motorTestCmd);
    // One line per 5 ms tick, never blocking: MT <ms> <cmd> <speedL> <speedR> <feedback age ms>
    char line[64];
    const unsigned long nowMs = millis();
    const int n = snprintf(line, sizeof(line), "MT %lu %d %.0f %.0f %lu\n", nowMs,
        robotState.motorTestCmd, robotState.leftWheelSpeed, robotState.rightWheelSpeed,
        nowMs - robotState.lastMotorFeedbackMs);
    if (n > 0 && n < static_cast<int>(sizeof(line))) {
        logLine(line, n);
    }
    return true;
}

void runControlLoop(float dtSeconds) {
    if (robotState.resetBalanceRequested) {
        balanceController.reset();
        robotState.velIntegral = 0.0f;
        robotState.targetPitchDeg = 0.0f;
        robotState.resetBalanceRequested = false;
        velocityEstimator.reset();
    }
    if (runMotorTest()) {
        return;
    }
#if IMU_USE_STUB
    // The stub reports a permanently upright robot and must never drive motors.
    if (robotState.enabled) {
        stopRobot("IMU_STUB");
    } else {
        Send(0, 0);
    }
    return;
#endif

    if (!imu.isReady()) {
        if (robotState.enabled && !latchedImuFault) {
            latchedImuFault = true;
            stopRobot("IMU_INIT");
        }
        Send(0, 0);
        return;
    }

    if (!imu.update()) {
        if (!latchedImuFault) {
            latchedImuFault = true;
            stopRobot("IMU");
        }
        Send(0, 0);
        return;
    }

    latchedImuFault = false;

    robotState.pitchDeg = imu.getPitchDeg() - robotState.pitchTrimDeg;
    robotState.pitchRateDegPerSec = imu.getPitchRateDegPerSec();
    robotState.forwardAccel = imu.getForwardAcceleration();
    robotState.rawAccelX = imu.rawAccelX;
    robotState.rawAccelY = imu.rawAccelY;
    robotState.rawAccelZ = imu.rawAccelZ;
    robotState.rawRoll = imu.rawRoll;
    robotState.rawPitch = imu.rawPitch;
    robotState.accelCorrection = accelerationCorrection(
        robotState.forwardAccel, robotState.accelGain,
        MAX_ACCEL_OUTPUT, robotState.pitchDeg);
    robotState.lastImuUpdateMs = millis();
    const bool wheelFresh = robotState.lastMotorFeedbackMs != 0 &&
        millis() - robotState.lastMotorFeedbackMs <= WHEEL_FEEDBACK_STALE_MS;
    robotState.fusedVelocity = velocityEstimator.update(
        robotState.wheelVelocity, robotState.forwardAccel, dtSeconds,
        robotState.wheelDiameterMm, robotState.velocityFusionTau, wheelFresh);

    if (!robotState.enabled) {
        balanceController.reset();
        robotState.velIntegral = 0.0f;
        robotState.targetPitchDeg = 0.0f;
        Send(0, 0);
        return;
    }

    if (millis() - robotState.lastCommandMs > LINK_LOST_DISABLE_MS) {
        stopRobot("COMMAND_TIMEOUT");
        return;
    }
    if (millis() - robotState.lastMotorFeedbackMs > HOVER_FEEDBACK_TIMEOUT_MS) {
        stopRobot("HOVER_FEEDBACK");
        return;
    }
    if (commandTimedOut()) {
        holdInPlace();
    }

    if (tiltLimitExceeded()) {
        stopRobot("TILT_LIMIT");
        return;
    }

    balanceController.setTunings(
        robotState.balanceKp,
        robotState.balanceKi,
        robotState.balanceKd
    );

    balanceController.setDirectionalP(robotState.balanceKp, robotState.balanceKpBack);
    balanceController.setProportionalBoost(
        robotState.balancePBoost, robotState.balancePBoostWidth);
    balanceController.setDerivativeBoost(
        robotState.balanceDBoost, robotState.balanceDWidth);

    robotState.targetPitchDeg = velocityLoop(dtSeconds);

    const BalanceOutput output = balanceController.update(
        robotState.targetPitchDeg,
        robotState.targetAngular,
        robotState.pitchDeg,
        robotState.pitchRateDegPerSec,
        dtSeconds
    );

    const float correctedSpeed = constrain(
        output.speed + FORWARD_MOTOR_SIGN * robotState.accelCorrection,
        -MAX_BALANCE_OUTPUT, MAX_BALANCE_OUTPUT);
    const int16_t speed = normalizedToHoverboard(correctedSpeed);
    const int16_t steer = normalizedToHoverboard(output.steer);

    if (++rlTickPhase >= 2) {
        rlTickPhase = 0;
        const float accelFwd = IMU_FORWARD_ACCEL_SIGN * robotState.rawAccelY;
        const float battery = robotState.batteryVoltage > 1.0f ? robotState.batteryVoltage : 37.0f;
        const float wheelFwd = RL_DRIVE_SIGN * robotState.wheelVelocity;
        if (!rlState.fresh) {
            rlState.u = RL_DRIVE_SIGN * rlAppliedCmd / static_cast<float>(MAX_HOVERBOARD_COMMAND);
            // Creep gain (as the sim viewer's): the tick below adds -(wheel - target)/60 * 0.01 rev
            // after a 0.999500125 leak; pre-adjust so it adds RL_CREEP_GAIN times that instead.
            const float added = -(wheelFwd - rlState.target) / 60.0f * 0.01f;
            rlState.integral += (RL_CREEP_GAIN - 1.0f) * added / 0.999500125f;
        }
        const uint32_t t0 = micros();
        // One call: Arduino's constrain() is a macro that would evaluate (and step) the policy up to 3 times.
        const int16_t rlCmd = static_cast<int16_t>(RL_DRIVE_SIGN * bizbot_policy_tick(
            &rlState, robotState.pitchDeg - RL_PITCH_TRIM_DEG, accelFwd - RL_ACCEL_TRIM_MPS2, wheelFwd, battery, robotState.targetRpm));
        rlCmdHeld = constrain(rlCmd, -MAX_HOVERBOARD_COMMAND, MAX_HOVERBOARD_COMMAND);
        const uint32_t us = micros() - t0;
        char line[112];
        const int n = snprintf(line, sizeof(line), "RL %lu %.2f %.3f %.1f %.2f %d %d %lu\n",
            static_cast<unsigned long>(millis()), robotState.pitchDeg, accelFwd, wheelFwd,
            battery, speed, rlCmdHeld, static_cast<unsigned long>(us));
        if (n > 0 && n < static_cast<int>(sizeof(line))) {
            logLine(line, n);
        }
        // DX <imu age 0.1ms> <imu packets> <imu bad reads> <hover age 0.1ms> <hover good> <hover bad> <speedL> <speedR> <roll> <yaw>
        // Counts are since the previous DX line (one per policy tick, right after its RL line).
        static uint32_t dxImuPackets = 0, dxImuBad = 0, dxFbGood = 0, dxFbBad = 0;
        const uint32_t dxNowUs = micros();
        const int m = snprintf(line, sizeof(line), "DX %lu %lu %lu %lu %lu %lu %d %d %.1f %.1f\n",
            static_cast<unsigned long>((dxNowUs - imu.lastPacketUs()) / 100),
            static_cast<unsigned long>(imu.packets - dxImuPackets),
            static_cast<unsigned long>(imu.badReads - dxImuBad),
            static_cast<unsigned long>((dxNowUs - lastFeedbackUs) / 100),
            static_cast<unsigned long>(fbGood - dxFbGood),
            static_cast<unsigned long>(fbBad - dxFbBad),
            static_cast<int>(Feedback.speedL_meas), static_cast<int>(Feedback.speedR_meas),
            imu.rawRoll, imu.rawYaw);
        dxImuPackets = imu.packets;
        dxImuBad = imu.badReads;
        dxFbGood = fbGood;
        dxFbBad = fbBad;
        if (m > 0 && m < static_cast<int>(sizeof(line))) {
            logLine(line, m);
        }
    }
    rlAppliedCmd = rlCmdHeld;
    int16_t rlOut = rlCmdHeld;
    if (rlOut != 0) {
        rlOut = constrain(rlOut + (rlOut > 0 ? RL_DZ_COMP : -RL_DZ_COMP),
                          -MAX_HOVERBOARD_COMMAND, MAX_HOVERBOARD_COMMAND);
    }
    const int16_t turn = static_cast<int16_t>(robotState.turnCommand);
    // DRIVE steer is subtracted: added, A/D turned the robot the wrong way.
    const int16_t steerOut = constrain(steer - turn, -MAX_HOVERBOARD_COMMAND, MAX_HOVERBOARD_COMMAND);
    Send(steerOut, rlOut);

#if PID_DEBUG
    static uint32_t lastPidDebugMs = 0;
    const uint32_t nowMs = millis();
    if (nowMs - lastPidDebugMs >= 500) {
        lastPidDebugMs = nowMs;
        // Send one complete line to the active controller connection.
        char line[256];
        const int length = snprintf(
            line, sizeof(line),
            "PID pitch=%.2f trim=%.2f target=%.2f kp=%.4f ki=%.4f kd=%.4f "
            "p=%.4f i=%.4f d=%.4f out=%.3f cmd=%d accel=%.3f ka=%.3f acorr=%.3f\n",
            robotState.pitchDeg,
            robotState.pitchTrimDeg,
            robotState.targetPitchDeg,
            robotState.balanceKp, robotState.balanceKi, robotState.balanceKd,
            balanceController.lastPTerm(), balanceController.lastITerm(),
            balanceController.lastDTerm(), correctedSpeed, speed,
            robotState.forwardAccel, robotState.accelGain, robotState.accelCorrection
        );
        if (length > 0 && length < static_cast<int>(sizeof(line))) {
            logLine(line, length);   // skip a diagnostic rather than wait for buffer space
        }
    }
#endif
}

void balanceTask(void*);

void setup() {
    stateLock = xSemaphoreCreateMutex();
    DebugSerial.setTxBufferSize(512);
    DebugSerial.begin(115200);

    HoverSerial.begin(
        HOVER_SERIAL_BAUD,
        SERIAL_8N1,
        HOVER_RX_PIN,
        HOVER_TX_PIN
    );

    Send(0, 0);
    startWifiControl();

    if (!imu.begin()) {
        robotState.enabled = false;
        DebugSerial.println("FAULT IMU_INIT");
    } else {
        DebugSerial.println("OK IMU_INIT");
    }

    robotState.wheelDiameterMm = WHEEL_DIAMETER_MM;
    robotState.balanceKp = BALANCE_KP;
    robotState.balanceKpBack = BALANCE_KP;
    robotState.balanceKi = BALANCE_KI;
    robotState.balanceKd = BALANCE_KD;
    robotState.balancePBoost = BALANCE_P_BOOST_DEG;
    robotState.balancePBoostWidth = BALANCE_P_BOOST_WIDTH_DEG;
    robotState.balanceDBoost = BALANCE_D_BOOST;
    robotState.balanceDWidth = BALANCE_D_WIDTH_DEG;
    robotState.accelGain = ACCEL_GAIN;
    robotState.velKp = VEL_KP;
    robotState.velKi = VEL_KI;
    robotState.velSign = VEL_SIGN;
    robotState.pitchTrimDeg = loadPitchOffset(PITCH_TRIM_DEG);

    robotState.lastCommandMs = millis();
    DebugSerial.println("BizBot firmware ready");
    // Core 1 with loop() (Wi-Fi runs on core 0); priority 10 preempts loop() (priority 1).
    xTaskCreatePinnedToCore(balanceTask, "balance", 8192, nullptr, 10, nullptr, 1);
}

// DIAGNOSTIC, never blocking: STALL <ms> <where> <gap_us> <work_us>
//   BAL:  a balance tick started more than 15 ms after the previous one (gap) and took work_us
//   CMD:  one pass of command handling took gap_us (only commands wait; balance does not)
void reportStall(const char* where, uint32_t gapUs, uint32_t workUs) {
    char line[80];
    const int n = snprintf(line, sizeof(line), "STALL %lu %s %lu %lu\n",
        static_cast<unsigned long>(millis()), where,
        static_cast<unsigned long>(gapUs), static_cast<unsigned long>(workUs));
    if (n > 0 && n < static_cast<int>(sizeof(line))) {
        logLine(line, n);
    }
}

// Every CONTROL_PERIOD_US on a fixed schedule: hoverboard feedback, IMU, safety, policy, command.
void balanceTask(void*) {
    TickType_t wake = xTaskGetTickCount();
    uint32_t lastUs = micros();
    for (;;) {
        vTaskDelayUntil(&wake, pdMS_TO_TICKS(CONTROL_PERIOD_US / 1000));
        const uint32_t now = micros();
        const uint32_t elapsedUs = now - lastUs;
        lastUs = now;

        xSemaphoreTake(stateLock, portMAX_DELAY);
        if (robotState.enabled && !wasEnabled) {
            onEnabled();
        }
        wasEnabled = robotState.enabled;
        Receive();
        if (elapsedUs > 100000 && robotState.enabled) {
            stopRobot("CONTROL_OVERRUN");
        }
        runControlLoop(fminf(elapsedUs * 1e-6f, 0.1f));
        xSemaphoreGive(stateLock);

        if (elapsedUs > 15000) {
            reportStall("BAL", elapsedUs, micros() - now);
        }
    }
}

// Lowest priority: commands (Wi-Fi / USB), then servos.
void loop() {
    const uint32_t t0 = micros();
    updateCommandInput();
    const uint32_t t1 = micros();
    if (t1 - t0 > 15000) {
        reportStall("CMD", t1 - t0, 0);
    }
    updateServos();
    vTaskDelay(1);
}
