#pragma once

#include "CoreMinimal.h"

class UNREAL_SIM_API FDroneStateTransformUtils
{
public:
    // Incoming packets use the canonical sim contract: meters, radians,
    // right-handed x-forward/y-left/z-up. Unreal uses centimeters, degrees,
    // left-handed X-forward/Y-right/Z-up.
    static FVector SimPositionMetersToUnrealCm(double XMeters, double YMeters, double ZMeters);
    static FRotator SimEulerRadiansToUnrealRotator(double RollRadians, double PitchRadians, double YawRadians);
    static FVector SimLinearVelocityToUnrealCmPerSec(double VX, double VY, double VZ);
    static FVector SimAngularVelocityToUnrealDegPerSec(double P, double Q, double R);
};
