#pragma once

#include "CoreMinimal.h"
#include "DroneStateTypes.generated.h"

USTRUCT(BlueprintType)
struct UNREAL_SIM_API FDroneHealthState
{
    GENERATED_BODY()

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    bool bIsValid = false;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    float Lambda1 = 1.0f;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    float Lambda2 = 1.0f;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    float Lambda3 = 1.0f;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    float Lambda4 = 1.0f;
};

USTRUCT(BlueprintType)
struct UNREAL_SIM_API FDroneBiasState
{
    GENERATED_BODY()

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    bool bIsValid = false;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    float DPhi = 0.0f;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    float DTheta = 0.0f;
};

USTRUCT(BlueprintType)
struct UNREAL_SIM_API FDroneStateSnapshot
{
    GENERATED_BODY()

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    bool bIsValid = false;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    FString SchemaVersion;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    FString SessionId;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    double SimulationTimeSeconds = 0.0;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    int32 Frame = INDEX_NONE;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    FVector LocationCm = FVector::ZeroVector;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    FRotator RotationDeg = FRotator::ZeroRotator;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    FVector LinearVelocityCmPerSec = FVector::ZeroVector;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    FVector AngularVelocityDegPerSec = FVector::ZeroVector;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    FDroneHealthState Health;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    FDroneBiasState Bias;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone State")
    double LocalReceiveTimeSeconds = 0.0;

    FTransform ToTransform() const
    {
        return FTransform(RotationDeg, LocationCm);
    }
};
