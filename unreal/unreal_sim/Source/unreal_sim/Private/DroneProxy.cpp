#include "DroneProxy.h"

#include "Components/SceneComponent.h"
#include "Components/StaticMeshComponent.h"
#include "DroneStateReceiverComponent.h"

ADroneProxy::ADroneProxy()
{
    PrimaryActorTick.bCanEverTick = false;

    SceneRoot = CreateDefaultSubobject<USceneComponent>(TEXT("SceneRoot"));
    SetRootComponent(SceneRoot);

    VisualMesh = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("VisualMesh"));
    VisualMesh->SetupAttachment(SceneRoot);
    VisualMesh->SetMobility(EComponentMobility::Movable);
    VisualMesh->SetSimulatePhysics(false);
    VisualMesh->SetCollisionEnabled(ECollisionEnabled::NoCollision);

    StateReceiverComponent = CreateDefaultSubobject<UDroneStateReceiverComponent>(TEXT("DroneStateReceiver"));
}

void ADroneProxy::ApplyExternalState(const FDroneStateSnapshot& Snapshot, const bool bInIsStale)
{
    if (!Snapshot.bIsValid || Snapshot.LocationCm.ContainsNaN() || Snapshot.RotationDeg.ContainsNaN())
    {
        return;
    }

    CurrentAppliedState = Snapshot;

    if (bIsStreamStale != bInIsStale)
    {
        bIsStreamStale = bInIsStale;
        HandleStreamStaleChanged(bIsStreamStale);
    }

    FRotator SafeRotation = Snapshot.RotationDeg;
    SafeRotation.Normalize();

    SetActorLocationAndRotation(
        Snapshot.LocationCm,
        SafeRotation,
        false,
        nullptr,
        ETeleportType::TeleportPhysics
    );
}
