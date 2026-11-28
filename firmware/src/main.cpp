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
#include <esp_timer.h>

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
#include "control/Navigator.h"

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

// Wi-Fi output has one sender, telemetryTask(), so no other task ever waits on the network stack. Every socket call
// queues a message to lwIP's thread and waits for it (no core locking); the balance task sent 200+ lines a second
// itself and missed ticks while Wi-Fi was congested (11-27: 128 late ticks a minute, up to 58 ms, 2.5x as often on
// ticks with an extra line). Now logLine() only copies a line into telemetryRing (dropped whole if full), and every
// TELEMETRY_PERIOD_MS the task sends command replies first, then the buffered lines as one packet (~50 packets a
// second instead of 200+). Line contents are unchanged.
// Command replies waiting to be sent (loop() appends, telemetryTask() sends; both under replyLock).
uint8_t pendingReply[1024];   // holds the longest reply (STATE, ~650 bytes); static RAM is nearly full
size_t pendingReplyLength = 0;
SemaphoreHandle_t replyLock = nullptr;
constexpr size_t TELEMETRY_RING_BYTES = 40960;   // ~4 s of telemetry (longest 11-27 blackout 4.4 s); heap, setup()
constexpr uint32_t TELEMETRY_PERIOD_MS = 20;
uint8_t* telemetryRing = nullptr;
size_t ringHead = 0, ringLen = 0;                // guarded by ringMux
portMUX_TYPE ringMux = portMUX_INITIALIZER_UNLOCKED;
volatile uint32_t telemetryDropped = 0;

// One log line, never blocking: queued for the Wi-Fi controller if there is one, else to USB if it has room.
void logLine(const char* line, int n) {
    if (n <= 0) return;
    const int fd = logFd;
    if (fd >= 0) {
        if (!telemetryRing) return;
        const size_t len = static_cast<size_t>(n);
        portENTER_CRITICAL(&ringMux);
        if (TELEMETRY_RING_BYTES - ringLen >= len) {
            const size_t tail = (ringHead + ringLen) % TELEMETRY_RING_BYTES;
            const size_t first = len < TELEMETRY_RING_BYTES - tail ? len : TELEMETRY_RING_BYTES - tail;
            memcpy(telemetryRing + tail, line, first);
            memcpy(telemetryRing, line + first, len - first);
            ringLen += len;
        } else {
            ++telemetryDropped;
        }
        portEXIT_CRITICAL(&ringMux);
    } else if (DebugSerial.availableForWrite() >= n) {
        DebugSerial.write(reinterpret_cast<const uint8_t*>(line), n);
    }
}

// The only Wi-Fi sender: replies first, then buffered telemetry, never blocking (MSG_DONTWAIT).
void telemetryTask(void*) {
    constexpr size_t CHUNK = 1436;   // one TCP segment; on the heap (static RAM is full)
    uint8_t* chunk = static_cast<uint8_t*>(malloc(CHUNK));
    if (!chunk || !telemetryRing || !replyLock) {   // out of memory at boot: no Wi-Fi output (balance unaffected)
        for (;;) vTaskDelay(pdMS_TO_TICKS(1000));
    }
    int lastFd = -1;
    for (;;) {
        vTaskDelay(pdMS_TO_TICKS(TELEMETRY_PERIOD_MS));
        const int fd = logFd;
        if (fd != lastFd) {   // new or no controller: drop what was meant for the old one
            portENTER_CRITICAL(&ringMux);
            ringLen = 0;
            portEXIT_CRITICAL(&ringMux);
            lastFd = fd;
        }
        if (fd < 0) continue;
        xSemaphoreTake(replyLock, portMAX_DELAY);
        if (pendingReplyLength > 0) {
            const int sent = send(fd, pendingReply, pendingReplyLength, MSG_DONTWAIT);
            if (sent > 0) {
                memmove(pendingReply, pendingReply + sent, pendingReplyLength - sent);
                pendingReplyLength -= sent;
            }
        }
        const bool repliesWaiting = pendingReplyLength > 0;
        xSemaphoreGive(replyLock);
        if (repliesWaiting) continue;   // replies go first
        for (int k = 0; k < 8; ++k) {   // catch up after a stall, a few segments per wake
            portENTER_CRITICAL(&ringMux);
            const size_t len = ringLen < CHUNK ? ringLen : CHUNK;
            const size_t first = len < TELEMETRY_RING_BYTES - ringHead ? len : TELEMETRY_RING_BYTES - ringHead;
            memcpy(chunk, telemetryRing + ringHead, first);
            memcpy(chunk + first, telemetryRing, len - first);
            portEXIT_CRITICAL(&ringMux);
            if (len == 0) break;
            const int sent = send(fd, chunk, len, MSG_DONTWAIT);
            if (sent <= 0) break;
            portENTER_CRITICAL(&ringMux);
            ringHead = (ringHead + static_cast<size_t>(sent)) % TELEMETRY_RING_BYTES;
            ringLen -= static_cast<size_t>(sent);
            portEXIT_CRITICAL(&ringMux);
            if (static_cast<size_t>(sent) < len) break;
        }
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
// Subtracted from the forward accel the RL policy sees: standing balanced, the IMU reads gravity through its own
// tilt, -g sin(tilt), and the policy drives on it. That tilt is what the pitch trim (SET_TRIM, saved) measures, so
// the accel trim follows it: -g sin(trim). 11-23 (trim -1.88): +0.322, as the fixed 0.33 this replaces (+0.30..+0.43
// in the 11-22 logs). 11-25 after a remount (trim +3.62): -0.619, measured -0.618; the fixed 0.33 had fed the policy
// -0.95 m/s^2 at standstill and it could not hold still after stops or pushes. The RL log line prints the raw reading.
float rlAccelTrim() {
    return -9.80665f * sinf(robotState.pitchTrimDeg * 0.017453293f);
}
BizbotPolicyState rlState;
// Waypoint navigation on the robot (control/Navigator.h): heap-allocated in setup() (static RAM is nearly full).
nav::Navigator* navigator = nullptr;
bool navWasActive = false;   // the navigator set the target last tick: zero it once when it stops
int navTelemetryPhase = 0;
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

// Every command frame goes out twice, the copy HOVER_REPEAT_US after the original, from a one-shot timer. The
// hoverboard drops a frame that is still arriving when its own 5 ms loop takes its serial input (inferred from the
// command echo in DX): with frames at random times that cost ~13% of them, independently (11-27 15:13); once batched
// telemetry made the 5 ms balance tick exact, the frames locked near that instant and 53% were lost in runs of up to
// 410 ms while the motors kept the last frame (15:44). A frame takes ~0.7 ms on the wire, so of two copies half a
// loop apart at most one can hit that instant, whatever the phase.
constexpr uint64_t HOVER_REPEAT_US = 2500;
esp_timer_handle_t hoverRepeatTimer = nullptr;
SerialCommand hoverRepeatFrame;
portMUX_TYPE hoverRepeatMux = portMUX_INITIALIZER_UNLOCKED;

void sendHoverRepeat(void*) {   // esp_timer task
    SerialCommand frame;
    portENTER_CRITICAL(&hoverRepeatMux);
    frame = hoverRepeatFrame;
    portEXIT_CRITICAL(&hoverRepeatMux);
    HoverSerial.write(reinterpret_cast<uint8_t*>(&frame), sizeof(frame));
}

void Send(int16_t steer, int16_t speed) {
    Command.start = START_FRAME;
    Command.steer = steer;
    Command.speed = speed;
    Command.checksum =
        static_cast<uint16_t>(Command.start ^ Command.steer ^ Command.speed);
    HoverSerial.write(reinterpret_cast<uint8_t*>(&Command), sizeof(Command));
    if (hoverRepeatTimer) {
        esp_timer_stop(hoverRepeatTimer);   // a copy of an older frame still pending is replaced by this one
        portENTER_CRITICAL(&hoverRepeatMux);
        hoverRepeatFrame = Command;
        portEXIT_CRITICAL(&hoverRepeatMux);
        esp_timer_start_once(hoverRepeatTimer, HOVER_REPEAT_US);
    }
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
    if (navigator) navigator->balanceOff();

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
    if (n > 0 && n < static_cast<int>(sizeof(line)) && logFd >= 0) {
        logLine(line, n);   // Wi-Fi only: the USB copy is printed above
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

// Bytes already read from a socket or the USB port, handed to a CommandParser as a Stream.
struct BytesStream : public Stream {
    const uint8_t* data;
    size_t n, i = 0;
    BytesStream(const uint8_t* d, size_t len) : data(d), n(len) {}
    int available() override { return static_cast<int>(n - i); }
    int read() override { return i < n ? data[i++] : -1; }
    int peek() override { return i < n ? data[i] : -1; }
    size_t write(uint8_t) override { return 0; }
};

void updateCommandInput() {
    ReplyBuffer reply;
    bool replyToWifi = false;

    // All socket calls happen before taking stateLock: they can block for tens of ms to seconds when Wi-Fi is busy,
    // and the balance task waits on this lock (11-24/25 logs: 84 of 98 and 24 of 25 balance-loop stalls ended with
    // a command pass, up to 193 ms -> CONTROL_OVERRUN). The lock is held only to apply what was read.
    bool wifiConnected =
        wifiControlClient && wifiControlClient.connected();
    bool lostController = false, newController = false;

    if (!wifiConnected && wifiControlWasConnected) {
        logFd = -1;
        wifiControlClient.stop();
        lostController = true;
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
            wifiControlClient = candidate;
            wifiControlClient.setNoDelay(true);
            wifiConnected = true;
            newController = true;
            logFd = wifiControlClient.fd();

            DebugSerial.print("WiFi controller connected: ");
            DebugSerial.println(wifiControlClient.remoteIP());
        }
    }

    wifiControlWasConnected = wifiConnected;

    uint8_t input[256];
    size_t inputLength = 0;
    if (wifiConnected) {
        // Wi-Fi owns control while connected. Do not queue stale USB commands.
        discardUsbCommands();
        const int ready = wifiControlClient.available();
        if (ready > 0) {
            const int got = wifiControlClient.read(input, min(ready, static_cast<int>(sizeof(input))));
            inputLength = got > 0 ? static_cast<size_t>(got) : 0;
        }
        replyToWifi = true;
    } else {
        while (inputLength < sizeof(input) && DebugSerial.available() > 0) {
            input[inputLength++] = static_cast<uint8_t>(DebugSerial.read());
        }
    }

    xSemaphoreTake(stateLock, portMAX_DELAY);
    if (lostController) {
        holdInPlace();   // keeps balancing; disables after LINK_LOST_DISABLE_MS without a command
        if (navigator) navigator->stop("controller disconnected");
    }
    if (newController) {
        wifiCommandParser.reset();
        holdInPlace();   // a reconnecting laptop takes over a balancing robot without dropping it
        if (navigator) navigator->stop("new controller connected");
    }
    BytesStream bytes(input, inputLength);
    if (wifiConnected) {
        wifiCommandParser.update(bytes, reply, robotState);
    } else {
        usbCommandParser.update(bytes, reply, robotState);
    }
    xSemaphoreGive(stateLock);

    if (lostController || newController || (replyToWifi && reply.n > 0)) {
        xSemaphoreTake(replyLock, portMAX_DELAY);
        if (lostController || newController) {
            pendingReplyLength = 0;   // replies for a connection that is gone
        }
        if (replyToWifi) {   // queued; telemetryTask() sends it (whatever does not fit is dropped, as before)
            const size_t room = sizeof(pendingReply) - pendingReplyLength;
            const size_t take = reply.n < room ? reply.n : room;
            memcpy(pendingReply + pendingReplyLength, reply.buf, take);
            pendingReplyLength += take;
        }
        xSemaphoreGive(replyLock);
    }
    if (!replyToWifi && reply.n > 0) {
        DebugSerial.write(reply.buf, reply.n);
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
    if (commandTimedOut() && !(navigator && navigator->active())) {   // navigating: the navigator sets the target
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
        if (navigator) {   // dead reckoning every policy tick; while navigating it sets the target and steer
            const nav::Output n = navigator->tick(millis(), wheelFwd, imu.rawYaw, robotState.wheelDiameterMm,
                                                  millis() - robotState.lastCommandMs);
            if (n.command) {
                robotState.targetRpm = n.targetRpm;
                robotState.turnCommand = n.steer;
                navWasActive = true;
            } else if (navWasActive) {
                robotState.targetRpm = 0.0f;
                robotState.turnCommand = 0.0f;
                navWasActive = false;
            }
            if (n.zeroIntegral) {
                rlState.integral = 0.0f;
            }
        }
        if (robotState.rlZeroRequest) {   // RL_ZERO: forget what it lags the target, so it stops where it is
            robotState.rlZeroRequest = false;
            rlState.integral = 0.0f;
        }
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
            &rlState, robotState.pitchDeg - RL_PITCH_TRIM_DEG, accelFwd - rlAccelTrim(), wheelFwd, battery, robotState.targetRpm));
        rlCmdHeld = constrain(rlCmd, -MAX_HOVERBOARD_COMMAND, MAX_HOVERBOARD_COMMAND);
        const uint32_t us = micros() - t0;
        char line[160];   // RL and DX lines (DX up to ~130 characters)
        const int n = snprintf(line, sizeof(line), "RL %lu %.2f %.3f %.1f %.2f %d %d %lu\n",
            static_cast<unsigned long>(millis()), robotState.pitchDeg, accelFwd, wheelFwd,
            battery, speed, rlCmdHeld, static_cast<unsigned long>(us));
        if (n > 0 && n < static_cast<int>(sizeof(line))) {
            logLine(line, n);
        }
        // DX <imu age 0.1ms> <imu packets> <imu bad reads> <hover age 0.1ms> <hover good> <hover bad> <speedL> <speedR> <roll> <yaw>
        //    <hover cmd1> <hover cmd2> <sent steer> <sent speed>: what the hoverboard's latest feedback frame says it
        //    received (steer, speed) next to the last frame sent to it (11-27: wheels ignored +400 for ~300 ms)
        // Counts are since the previous DX line (one per policy tick, right after its RL line).
        static uint32_t dxImuPackets = 0, dxImuBad = 0, dxFbGood = 0, dxFbBad = 0;
        const uint32_t dxNowUs = micros();
        const int m = snprintf(line, sizeof(line), "DX %lu %lu %lu %lu %lu %lu %d %d %.1f %.1f %d %d %d %d\n",
            static_cast<unsigned long>((dxNowUs - imu.lastPacketUs()) / 100),
            static_cast<unsigned long>(imu.packets - dxImuPackets),
            static_cast<unsigned long>(imu.badReads - dxImuBad),
            static_cast<unsigned long>((dxNowUs - lastFeedbackUs) / 100),
            static_cast<unsigned long>(fbGood - dxFbGood),
            static_cast<unsigned long>(fbBad - dxFbBad),
            static_cast<int>(Feedback.speedL_meas), static_cast<int>(Feedback.speedR_meas),
            imu.rawRoll, imu.rawYaw, static_cast<int>(Feedback.cmd1), static_cast<int>(Feedback.cmd2),
            static_cast<int>(Command.steer), static_cast<int>(Command.speed));
        dxImuPackets = imu.packets;
        dxImuBad = imu.badReads;
        dxFbGood = fbGood;
        dxFbBad = fbBad;
        if (m > 0 && m < static_cast<int>(sizeof(line))) {
            logLine(line, m);
        }
        if (navigator) {
            // NAV <event>, and 10 times a second:
            // NV <ms> <state> <x> <y> <heading> <target> <steer> <dist_goal> <passed> <corrections> <w_des> <w_meas>
            //    <lookahead x> <lookahead y> <owed m>
            char ev[100];
            while (navigator->popEvent(ev, sizeof(ev))) {
                char evLine[112];
                const int k = snprintf(evLine, sizeof(evLine), "NAV %s\n", ev);
                if (k > 0 && k < static_cast<int>(sizeof(evLine))) logLine(evLine, k);
            }
            if (++navTelemetryPhase >= 10) {
                navTelemetryPhase = 0;
                const nav::Navigator& nv = *navigator;
                const float owed = rlState.integral * 3.14159265f * robotState.wheelDiameterMm / 1000.0f;
                char nvLine[176];
                const int k = snprintf(nvLine, sizeof(nvLine),
                    "NV %lu %s %.3f %.3f %.1f %.1f %.1f %.3f %d %d %.1f %.1f %.3f %.3f %.3f\n",
                    static_cast<unsigned long>(millis()), nav::stateName(nv.state()), nv.x, nv.y, nv.heading,
                    nv.target, nv.steerOut, nv.distGoal, nv.passed, nv.corrections, nv.wDes, nv.wMeas,
                    nv.lookX, nv.lookY, owed);
                if (k > 0 && k < static_cast<int>(sizeof(nvLine))) logLine(nvLine, k);
            }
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
    navigator = new nav::Navigator();
    esp_timer_create_args_t repeatArgs = {};
    repeatArgs.callback = &sendHoverRepeat;
    repeatArgs.name = "hover_repeat";
    if (esp_timer_create(&repeatArgs, &hoverRepeatTimer) != ESP_OK) {
        hoverRepeatTimer = nullptr;   // frames then go out once, as before
    }
    telemetryRing = static_cast<uint8_t*>(malloc(TELEMETRY_RING_BYTES));
    replyLock = xSemaphoreCreateMutex();
    // Core 1 below balance (10), above loop() (1): it may wait on the network stack; nothing else does.
    xTaskCreatePinnedToCore(telemetryTask, "telemetry", 4096, nullptr, 2, nullptr, 1);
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
