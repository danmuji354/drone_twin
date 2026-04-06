#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "DroneStateTypes.h"
#include "DroneProxy.generated.h"

class UDroneStateReceiverComponent;
class USceneComponent;
class UStaticMeshComponent;

UCLASS(Blueprintable)
class UNREAL_SIM_API ADroneProxy : public AActor
{
    GENERATED_BODY()

public:
    ADroneProxy();

    UFUNCTION(BlueprintCallable, Category = "Drone Twin")
    void ApplyExternalState(const FDroneStateSnapshot& Snapshot, bool bInIsStale);

    UFUNCTION(BlueprintPure, Category = "Drone Twin")
    UDroneStateReceiverComponent* GetStateReceiverComponent() const
    {
        return StateReceiverComponent;
    }

    UFUNCTION(BlueprintPure, Category = "Drone Twin")
    FDroneStateSnapshot GetCurrentAppliedState() const
    {
        return CurrentAppliedState;
    }

    UFUNCTION(BlueprintImplementableEvent, Category = "Drone Twin")
    void HandleStreamStaleChanged(bool bNowStale);

protected:
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone Twin")
    TObjectPtr<USceneComponent> SceneRoot;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone Twin")
    TObjectPtr<UStaticMeshComponent> VisualMesh;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone Twin")
    TObjectPtr<UDroneStateReceiverComponent> StateReceiverComponent;

    // Future RGB/depth/mask capture components should attach here or to
    // child sockets on the visual mesh. The receiver remains transport-only.
    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone Twin")
    FDroneStateSnapshot CurrentAppliedState;

    UPROPERTY(VisibleAnywhere, BlueprintReadOnly, Category = "Drone Twin")
    bool bIsStreamStale = true;
};
