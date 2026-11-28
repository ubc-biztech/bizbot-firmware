#pragma once

#include <Arduino.h>
#include "../robot/RobotState.h"

class CommandParser {
public:
    void update(Stream& input, Print& output, RobotState& state);
    // Drop any partial line (a new connection must not inherit the old one's bytes).
    void reset() { bufferLength = 0; discardingLine = false; }

private:
    static constexpr size_t MAX_COMMAND_LENGTH = 64;

    char buffer[MAX_COMMAND_LENGTH] = {};
    size_t bufferLength = 0;
    bool discardingLine = false;

    void handleCommand(
        const char* command,
        Print& output,
        RobotState& state
    );

    void handleNavCommand(
        const char* command,
        Print& output,
        RobotState& state
    );

    void handleVelocityCommand(
        const char* command,
        Print& output,
        RobotState& state
    );

    void handlePidCommand(
        const char* command,
        Print& output,
        RobotState& state
    );

    void handleTrimCommand(
        const char* command,
        Print& output,
        RobotState& state
    );

    void printState(
        Print& output,
        const RobotState& state
    );
};
