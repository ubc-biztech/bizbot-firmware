#include "Imu.h"

#include "../config.h"
#include "../control/AccelerationFeedback.h"

#include <Arduino.h>

#if !IMU_USE_STUB
#include <Adafruit_BNO08x_RVC.h>

namespace {
// Single physical IMU; keep the library object out of the header so nothing
// else that includes Imu.h pulls in the RVC library.
Adafruit_BNO08x_RVC rvc;

// The BNO085 UART-RVC stream is on UART1 (UART2 belongs to the hoverboard).
HardwareSerial ImuSerial(1);

// Select the mounted pitch axis from the RVC Euler angles (degrees in).
float selectPitchDeg(float roll, float pitch, float yaw) {
    switch (IMU_PITCH_SOURCE) {
        case IMU_PITCH_FROM_ROLL: return roll;
        case IMU_PITCH_FROM_YAW:  return yaw;
        default:                  return pitch;
    }
}

// IMU_MOUNT_FIX (config.h): turn a packet back into the original mount's frame. RVC angles are Z-Y-X Tait-Bryan
// (R = Rz(yaw) Ry(pitch) Rx(roll), body 'up' = third row of R); its accelerometer frame is that Euler frame with
// X and Y swapped and negated (checked on 13 upright/tilted readings, 11-21..11-24). With body vectors
// v_new = M v_old, R_old = R_new M; the accel turns by Q M^T Q with Q the X/Y swap.
void fixMount(BNO08x_RVC_Data& d) {
    if (IMU_MOUNT_FIX == IMU_MOUNT_NONE) return;
    const float k = 3.14159265f / 180.0f;
    const float cr = cosf(d.roll * k), sr = sinf(d.roll * k);
    const float cp = cosf(d.pitch * k), sp = sinf(d.pitch * k);
    const float cy = cosf(d.yaw * k), sy = sinf(d.yaw * k);
    const float R[3][3] = {
        {cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr},
        {sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr},
        {-sp, cp * sr, cp * cr}};
    // M maps an original-mount body vector to the new mount: quarter turn (x,y,z) -> (-y, x, z);
    // flipped: (x,y,z) -> (-y, -x, -z).
    const float f = IMU_MOUNT_FIX == IMU_MOUNT_QUARTER_FLIPPED ? -1.0f : 1.0f;
    float M[3][3] = {{0.0f, -1.0f, 0.0f}, {f, 0.0f, 0.0f}, {0.0f, 0.0f, f}};
    if (IMU_MOUNT_FIX == IMU_MOUNT_CUSTOM) {   // config.h IMU_MOUNT_MATRIX
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) M[i][j] = IMU_MOUNT_MATRIX[i][j];
    }
    float O[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            O[i][j] = R[i][0] * M[0][j] + R[i][1] * M[1][j] + R[i][2] * M[2][j];
    const float s = fmaxf(-1.0f, fminf(1.0f, -O[2][0]));
    d.pitch = asinf(s) / k;
    d.roll = atan2f(O[2][1], O[2][2]) / k;
    d.yaw = atan2f(O[1][0], O[0][0]) / k;
    // Accel: Euler-frame vector e = Q a, Q(x,y,z) = (-y,-x,z); original-frame a_old = Q M^T Q a_new.
    const float ex = -d.y_accel, ey = -d.x_accel, ez = d.z_accel;
    const float ox = M[0][0] * ex + M[1][0] * ey + M[2][0] * ez;   // M^T e
    const float oy = M[0][1] * ex + M[1][1] * ey + M[2][1] * ez;
    const float oz = M[0][2] * ex + M[1][2] * ey + M[2][2] * ez;
    d.x_accel = -oy;
    d.y_accel = -ox;
    d.z_accel = oz;
}
}  // namespace
#endif

bool Imu::begin() {
#if IMU_USE_STUB
    ready = true;
    return true;
#else
    // RVC is a one-way stream (sensor TX -> ESP32 RX only); no TX pin needed.
    ImuSerial.begin(IMU_UART_BAUD, SERIAL_8N1, IMU_UART_RX_PIN, -1);

#if IMU_UART_RAW_DUMP
    // Diagnostic: sample raw bytes for 3 s so we can see if anything arrives.
    Serial.print("IMU_RAW: sampling GPIO ");
    Serial.print(IMU_UART_RX_PIN);
    Serial.println(" @115200 for 3s...");
    uint32_t rawCount = 0;
    const unsigned long rawStart = millis();
    while (millis() - rawStart < 3000) {
        while (ImuSerial.available()) {
            const uint8_t b = ImuSerial.read();
            if (rawCount < 48) {
                if (b < 0x10) Serial.print('0');
                Serial.print(b, HEX);
                Serial.print(' ');
            }
            rawCount++;
        }
        delay(1);
    }
    Serial.print("\nIMU_RAW: ");
    Serial.print(rawCount);
    Serial.println(" bytes in 3s");
#endif

    if (!rvc.begin(&ImuSerial)) {
        ready = false;
        return false;
    }

    // RVC has no handshake, so presence is confirmed by receiving a real packet.
    BNO08x_RVC_Data packet;
    const unsigned long start = millis();
    while (millis() - start < IMU_UART_DETECT_MS) {
        if (rvc.read(&packet)) {
            fixMount(packet);
            pitchDeg = IMU_PITCH_SIGN *
                       selectPitchDeg(packet.roll, packet.pitch, packet.yaw);
            prevPitchDeg = pitchDeg;
            pitchRateDegPerSec = 0.0f;
            lastSampleUs = micros();
            lastReportMs = millis();
            ready = true;
            return true;
        }
    }

    ready = false;
    return false;
#endif
}

bool Imu::update() {
    if (!ready) {
        return false;
    }

#if IMU_USE_STUB
    pitchDeg = 0.0f;
    pitchRateDegPerSec = 0.0f;
    return true;
#else
    // Drain all queued RVC packets (non-blocking); act on the freshest one.
    BNO08x_RVC_Data packet;
    bool gotReport = false;
    while (true) {
        const int before = ImuSerial.available();
        if (rvc.read(&packet)) {
            gotReport = true;
            ++packets;
            continue;
        }
        // Same exit as before: the first false read ends the drain. Count it when it threw bytes away.
        if (ImuSerial.available() < before) {
            ++badReads;
        }
        break;
    }

    if (gotReport) {
        fixMount(packet);   // everything below (and the raw_* telemetry) sees the original mount's frame
        rawAccelX = packet.x_accel;
        rawAccelY = packet.y_accel;
        rawAccelZ = packet.z_accel;
        rawRoll = packet.roll;
        rawPitch = packet.pitch;
        rawYaw = packet.yaw;
        pitchDeg = IMU_PITCH_SIGN *
                   selectPitchDeg(packet.roll, packet.pitch, packet.yaw);

        // UART-RVC has no gyro; derive pitch rate by differentiating pitch and
        // low-pass filtering. Rate inherits the sign already baked into pitchDeg.
        const unsigned long nowUs = micros();
        const float dt = (nowUs - lastSampleUs) * 1e-6f;
        const float acceleration = IMU_FORWARD_ACCEL_SIGN *
            horizontalAcceleration(packet.x_accel, packet.y_accel,
                                   packet.z_accel, packet.roll, packet.pitch);
        if (!isfinite(acceleration)) return false;
        // Filter only on new sensor reports; use elapsed sensor time.
        const float alpha = dt / (IMU_ACCEL_FILTER_SECONDS + dt);
        forwardAcceleration += alpha * (acceleration - forwardAcceleration);
        if (lastSampleUs != 0 && dt > 0.0f) {
            const float rawRate = (pitchDeg - prevPitchDeg) / dt;
            pitchRateDegPerSec +=
                IMU_RATE_LPF_ALPHA * (rawRate - pitchRateDegPerSec);
        }
        lastSampleUs = nowUs;
        prevPitchDeg = pitchDeg;

        lastReportMs = millis();

#if IMU_DEBUG_EULER
        static uint32_t lastDebugMs = 0;
        const uint32_t nowMs = millis();
        if (nowMs - lastDebugMs >= 200) {
            lastDebugMs = nowMs;
            Serial.print("IMU rpy(deg)=");
            Serial.print(packet.roll, 1);
            Serial.print(',');
            Serial.print(packet.pitch, 1);
            Serial.print(',');
            Serial.print(packet.yaw, 1);
            Serial.print(" pitch=");
            Serial.print(pitchDeg, 1);
            Serial.print(" rate(dps)=");
            Serial.println(pitchRateDegPerSec, 1);
        }
#endif
    }

    // Stale data (sensor unresponsive / wiring fault) is a control fault.
    return (millis() - lastReportMs) <= IMU_STALE_TIMEOUT_MS;
#endif
}

bool Imu::isReady() const {
    return ready;
}

float Imu::getPitchDeg() const {
    return pitchDeg;
}

float Imu::getPitchRateDegPerSec() const {
    return pitchRateDegPerSec;
}
