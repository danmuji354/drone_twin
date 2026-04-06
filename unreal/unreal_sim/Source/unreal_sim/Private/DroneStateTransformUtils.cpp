#include "DroneStateTransformUtils.h"

FVector FDroneStateTransformUtils::SimPositionMetersToUnrealCm(
    const double XMeters,
    const double YMeters,
    const double ZMeters
)
{
    return FVector(
        XMeters * 100.0,
        -YMeters * 100.0,
        ZMeters * 100.0
    );
}

FRotator FDroneStateTransformUtils::SimEulerRadiansToUnrealRotator(
    const double RollRadians,
    const double PitchRadians,
    const double YawRadians
)
{
    return FRotator(
        FMath::RadiansToDegrees(PitchRadians),
        -FMath::RadiansToDegrees(YawRadians),
        -FMath::RadiansToDegrees(RollRadians)
    );
}

FVector FDroneStateTransformUtils::SimLinearVelocityToUnrealCmPerSec(
    const double VX,
    const double VY,
    const double VZ
)
{
    return FVector(
        VX * 100.0,
        -VY * 100.0,
        VZ * 100.0
    );
}

FVector FDroneStateTransformUtils::SimAngularVelocityToUnrealDegPerSec(
    const double P,
    const double Q,
    const double R
)
{
    return FVector(
        -FMath::RadiansToDegrees(P),
        FMath::RadiansToDegrees(Q),
        -FMath::RadiansToDegrees(R)
    );
}
