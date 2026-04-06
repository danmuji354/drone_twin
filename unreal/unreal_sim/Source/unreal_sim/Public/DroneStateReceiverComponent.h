#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "DroneStateTypes.h"
#include "DroneStateReceiverComponent.generated.h"

class FSocket;

UCLASS(ClassGroup = (DroneTwin), meta = (BlueprintSpawnableComponent))
class UNREAL_SIM_API UDroneStateReceiverComponent : public UActorComponent
{
    GENERATED_BODY()

public:
    UDroneStateReceiverComponent();

    virtual void BeginPlay() override;
    virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;
    virtual void TickComponent(
        float DeltaTime,
        ELevelTick TickType,
        FActorComponentTickFunction* ThisTickFunction
    ) override;

    UFUNCTION(BlueprintCallable, Category = "Drone Twin")
    bool RebindSocket();

    UFUNCTION(BlueprintPure, Category = "Drone Twin")
    bool HasReceivedState() const
    {
        return bHasLatestSnapshot;
    }

    UFUNCTION(BlueprintPure, Category = "Drone Twin")
    bool IsStreamStale() const
    {
        return bStreamStale;
    }

    UFUNCTION(BlueprintPure, Category = "Drone Twin")
    FDroneStateSnapshot GetLatestSnapshot() const
    {
        return LatestSnapshot;
    }

protected:
    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Drone Twin|Network")
    FString BindAddress = TEXT("0.0.0.0");

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Drone Twin|Network", meta = (ClampMin = "1", ClampMax = "65535"))
    int32 BindPort = 9900;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Drone Twin|Timing", meta = (ClampMin = "0.01"))
    float StaleTimeoutSeconds = 0.25f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Drone Twin|Timing")
    bool bEnableInterpolation = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Drone Twin|Timing", meta = (ClampMin = "0.0"))
    float InterpolationBackTimeSeconds = 0.05f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Drone Twin|Debug")
    bool bDebugLogging = true;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Drone Twin|Network", meta = (ClampMin = "1024"))
    int32 ReceiveBufferSizeBytes = 2 * 1024 * 1024;

    UPROPERTY(VisibleInstanceOnly, BlueprintReadOnly, Category = "Drone Twin|Runtime")
    bool bSocketBound = false;

    UPROPERTY(VisibleInstanceOnly, BlueprintReadOnly, Category = "Drone Twin|Runtime")
    bool bStreamStale = true;

    UPROPERTY(VisibleInstanceOnly, BlueprintReadOnly, Category = "Drone Twin|Runtime")
    FString ActiveSessionId;

    UPROPERTY(VisibleInstanceOnly, BlueprintReadOnly, Category = "Drone Twin|Runtime")
    int32 LatestFrame = INDEX_NONE;

    UPROPERTY(VisibleInstanceOnly, BlueprintReadOnly, Category = "Drone Twin|Runtime")
    double LatestSimulationTimeSeconds = 0.0;

    UPROPERTY(VisibleInstanceOnly, BlueprintReadOnly, Category = "Drone Twin|Runtime")
    double LastReceiveWallTimeSeconds = 0.0;

    UPROPERTY(VisibleInstanceOnly, BlueprintReadOnly, Category = "Drone Twin|Runtime")
    double LatestPacketAgeSeconds = 0.0;

    UPROPERTY(VisibleInstanceOnly, BlueprintReadOnly, Category = "Drone Twin|Runtime")
    int32 ReceivedPacketCount = 0;

    UPROPERTY(VisibleInstanceOnly, BlueprintReadOnly, Category = "Drone Twin|Runtime")
    FDroneStateSnapshot LatestSnapshot;

    UPROPERTY(VisibleInstanceOnly, BlueprintReadOnly, Category = "Drone Twin|Runtime")
    FDroneStateSnapshot PreviousSnapshot;

private:
    bool InitializeSocket();
    void ShutdownSocket();
    void PollSocket();
    void HandleReceivedPacket(const TArray<uint8>& PacketBytes);
    void ProcessIncomingSnapshot(const FDroneStateSnapshot& IncomingSnapshot);
    void ApplyCurrentState(double NowSeconds);
    void UpdateStaleState(double NowSeconds);
    FDroneStateSnapshot BuildInterpolatedSnapshot(double NowSeconds) const;
    bool IsCurrentStreamTimedOutAt(double NowSeconds) const;

    FSocket* ReceiveSocket = nullptr;
    bool bHasLatestSnapshot = false;
    bool bHasPreviousSnapshot = false;
    double LastParseWarningTimeSeconds = -1.0;
    double LastSchemaWarningTimeSeconds = -1.0;
    double LastOrderingWarningTimeSeconds = -1.0;
    double LastCrossSessionWarningTimeSeconds = -1.0;
    double LastOversizedPacketWarningTimeSeconds = -1.0;
};
