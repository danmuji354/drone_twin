#include "DroneStateReceiverComponent.h"

#include "Common/UdpSocketBuilder.h"
#include "Containers/StringConv.h"
#include "DroneProxy.h"
#include "DroneStateJsonParser.h"
#include "HAL/PlatformTime.h"
#include "Interfaces/IPv4/IPv4Address.h"
#include "Interfaces/IPv4/IPv4Endpoint.h"
#include "IPAddress.h"
#include "Sockets.h"
#include "SocketSubsystem.h"

DEFINE_LOG_CATEGORY_STATIC(LogDroneStateReceiver, Log, All);

namespace
{
constexpr TCHAR ExpectedSchemaVersion[] = TEXT("drone_state.v1");
constexpr double WarningLogCooldownSeconds = 1.0;
constexpr uint32 MaxAcceptedPacketBytes = 64 * 1024;

bool ShouldEmitWarning(double& LastWarningTimeSeconds, const double NowSeconds)
{
    if (LastWarningTimeSeconds >= 0.0 && (NowSeconds - LastWarningTimeSeconds) < WarningLogCooldownSeconds)
    {
        return false;
    }

    LastWarningTimeSeconds = NowSeconds;
    return true;
}

bool IsFiniteVector(const FVector& Value)
{
    return FMath::IsFinite(Value.X) && FMath::IsFinite(Value.Y) && FMath::IsFinite(Value.Z);
}

bool IsFiniteRotator(const FRotator& Value)
{
    return FMath::IsFinite(Value.Roll) && FMath::IsFinite(Value.Pitch) && FMath::IsFinite(Value.Yaw);
}

bool IsUsableSnapshot(const FDroneStateSnapshot& Snapshot)
{
    return Snapshot.bIsValid &&
        Snapshot.Frame >= 0 &&
        !Snapshot.SessionId.IsEmpty() &&
        FMath::IsFinite(Snapshot.SimulationTimeSeconds) &&
        FMath::IsFinite(Snapshot.LocalReceiveTimeSeconds) &&
        IsFiniteVector(Snapshot.LocationCm) &&
        IsFiniteRotator(Snapshot.RotationDeg) &&
        IsFiniteVector(Snapshot.LinearVelocityCmPerSec) &&
        IsFiniteVector(Snapshot.AngularVelocityDegPerSec);
}
}

UDroneStateReceiverComponent::UDroneStateReceiverComponent()
{
    PrimaryComponentTick.bCanEverTick = true;
    PrimaryComponentTick.bStartWithTickEnabled = true;
}

void UDroneStateReceiverComponent::BeginPlay()
{
    Super::BeginPlay();
    RebindSocket();
}

void UDroneStateReceiverComponent::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
    ShutdownSocket();
    Super::EndPlay(EndPlayReason);
}

void UDroneStateReceiverComponent::TickComponent(
    const float DeltaTime,
    const ELevelTick TickType,
    FActorComponentTickFunction* ThisTickFunction
)
{
    Super::TickComponent(DeltaTime, TickType, ThisTickFunction);

    PollSocket();

    const double NowSeconds = FPlatformTime::Seconds();
    UpdateStaleState(NowSeconds);
    ApplyCurrentState(NowSeconds);
}

bool UDroneStateReceiverComponent::RebindSocket()
{
    ShutdownSocket();
    return InitializeSocket();
}

bool UDroneStateReceiverComponent::InitializeSocket()
{
    FIPv4Address ParsedAddress;
    if (!FIPv4Address::Parse(BindAddress, ParsedAddress))
    {
        ParsedAddress = FIPv4Address::Any;
        UE_LOG(
            LogDroneStateReceiver,
            Warning,
            TEXT("Invalid bind address '%s'. Falling back to 0.0.0.0."),
            *BindAddress
        );
    }

    const FIPv4Endpoint Endpoint(ParsedAddress, BindPort);
    ReceiveSocket = FUdpSocketBuilder(*FString::Printf(TEXT("DroneStateReceiver_%s"), *GetNameSafe(GetOwner())))
        .AsNonBlocking()
        .AsReusable()
        .BoundToEndpoint(Endpoint)
        .WithReceiveBufferSize(ReceiveBufferSizeBytes);

    if (ReceiveSocket == nullptr)
    {
        bSocketBound = false;
        UE_LOG(
            LogDroneStateReceiver,
            Error,
            TEXT("Failed to bind UDP socket on %s:%d."),
            *Endpoint.Address.ToString(),
            Endpoint.Port
        );
        return false;
    }

    int32 AppliedBufferSize = ReceiveBufferSizeBytes;
    ReceiveSocket->SetReceiveBufferSize(ReceiveBufferSizeBytes, AppliedBufferSize);
    bSocketBound = true;

    UE_LOG(
        LogDroneStateReceiver,
        Log,
        TEXT("Drone UDP receiver bound to %s:%d with receive buffer %d bytes."),
        *Endpoint.Address.ToString(),
        Endpoint.Port,
        AppliedBufferSize
    );
    return true;
}

void UDroneStateReceiverComponent::ShutdownSocket()
{
    if (ReceiveSocket != nullptr)
    {
        ReceiveSocket->Close();
        ISocketSubsystem::Get(PLATFORM_SOCKETSUBSYSTEM)->DestroySocket(ReceiveSocket);
        ReceiveSocket = nullptr;
    }

    bSocketBound = false;
}

void UDroneStateReceiverComponent::PollSocket()
{
    if (ReceiveSocket == nullptr)
    {
        return;
    }

    uint32 PendingSize = 0;
    TArray<uint8> LatestDatagramThisTick;
    while (ReceiveSocket->HasPendingData(PendingSize))
    {
        if (PendingSize == 0)
        {
            break;
        }

        const double NowSeconds = FPlatformTime::Seconds();
        if (PendingSize > MaxAcceptedPacketBytes)
        {
            if (bDebugLogging && ShouldEmitWarning(LastOversizedPacketWarningTimeSeconds, NowSeconds))
            {
                UE_LOG(
                    LogDroneStateReceiver,
                    Warning,
                    TEXT("Discarding oversized UDP packet of %u bytes. Max accepted packet size is %u bytes."),
                    PendingSize,
                    MaxAcceptedPacketBytes
                );
            }

            TArray<uint8> DrainBuffer;
            DrainBuffer.SetNumUninitialized(static_cast<int32>(MaxAcceptedPacketBytes));
            int32 BytesRead = 0;
            ReceiveSocket->Recv(DrainBuffer.GetData(), DrainBuffer.Num(), BytesRead);
            continue;
        }

        TArray<uint8> Datagram;
        Datagram.SetNumUninitialized(static_cast<int32>(PendingSize));

        int32 BytesRead = 0;
        if (!ReceiveSocket->Recv(Datagram.GetData(), Datagram.Num(), BytesRead))
        {
            break;
        }

        Datagram.SetNum(BytesRead);
        if (!Datagram.IsEmpty())
        {
            // For visualization we only need the freshest state. Draining older
            // packets prevents the game thread from spending a whole tick
            // parsing stale backlog after a hitch.
            LatestDatagramThisTick = MoveTemp(Datagram);
        }
    }

    if (!LatestDatagramThisTick.IsEmpty())
    {
        HandleReceivedPacket(LatestDatagramThisTick);
    }
}

void UDroneStateReceiverComponent::HandleReceivedPacket(const TArray<uint8>& PacketBytes)
{
    if (PacketBytes.IsEmpty())
    {
        return;
    }

    TArray<uint8> NullTerminatedBytes = PacketBytes;
    NullTerminatedBytes.Add(0);
    const FString JsonPayload = UTF8_TO_TCHAR(reinterpret_cast<const char*>(NullTerminatedBytes.GetData()));
    const double NowSeconds = FPlatformTime::Seconds();

    FDroneStateSnapshot ParsedSnapshot;
    FString ParseError;
    if (!FDroneStateJsonParser::ParsePacket(JsonPayload, ParsedSnapshot, ParseError))
    {
        if (bDebugLogging && ShouldEmitWarning(LastParseWarningTimeSeconds, NowSeconds))
        {
            UE_LOG(LogDroneStateReceiver, Warning, TEXT("Rejected drone packet: %s"), *ParseError);
        }
        return;
    }

    if (ParsedSnapshot.SchemaVersion != ExpectedSchemaVersion)
    {
        if (bDebugLogging && ShouldEmitWarning(LastSchemaWarningTimeSeconds, NowSeconds))
        {
            UE_LOG(
                LogDroneStateReceiver,
                Warning,
                TEXT("Rejected packet with unsupported schema_version '%s'. Expected '%s'."),
                *ParsedSnapshot.SchemaVersion,
                ExpectedSchemaVersion
            );
        }
        return;
    }

    ParsedSnapshot.LocalReceiveTimeSeconds = NowSeconds;
    if (!IsUsableSnapshot(ParsedSnapshot))
    {
        if (bDebugLogging && ShouldEmitWarning(LastParseWarningTimeSeconds, NowSeconds))
        {
            UE_LOG(LogDroneStateReceiver, Warning, TEXT("Rejected packet because the validated snapshot was unusable."));
        }
        return;
    }
    ProcessIncomingSnapshot(ParsedSnapshot);
}

void UDroneStateReceiverComponent::ProcessIncomingSnapshot(const FDroneStateSnapshot& IncomingSnapshot)
{
    const double NowSeconds = IncomingSnapshot.LocalReceiveTimeSeconds;
    const bool bSameSession = bHasLatestSnapshot && IncomingSnapshot.SessionId == LatestSnapshot.SessionId;
    const bool bCurrentStreamTimedOut = IsCurrentStreamTimedOutAt(NowSeconds);

    if (bHasLatestSnapshot && !bSameSession && !bCurrentStreamTimedOut)
    {
        if (bDebugLogging && ShouldEmitWarning(LastCrossSessionWarningTimeSeconds, NowSeconds))
        {
            UE_LOG(
                LogDroneStateReceiver,
                Warning,
                TEXT("Ignoring packet from session '%s' while active session '%s' is still fresh."),
                *IncomingSnapshot.SessionId,
                *LatestSnapshot.SessionId
            );
        }
        return;
    }

    if (bSameSession)
    {
        const bool bNonIncreasingFrame = IncomingSnapshot.Frame <= LatestSnapshot.Frame;
        const bool bNonIncreasingSimTime = IncomingSnapshot.SimulationTimeSeconds <= LatestSnapshot.SimulationTimeSeconds;
        if (bNonIncreasingFrame || bNonIncreasingSimTime)
        {
            if (bDebugLogging && ShouldEmitWarning(LastOrderingWarningTimeSeconds, NowSeconds))
            {
                UE_LOG(
                    LogDroneStateReceiver,
                    Warning,
                    TEXT("Ignoring non-monotonic packet frame=%d t_sim=%.3f while latest frame=%d t_sim=%.3f."),
                    IncomingSnapshot.Frame,
                    IncomingSnapshot.SimulationTimeSeconds,
                    LatestSnapshot.Frame,
                    LatestSnapshot.SimulationTimeSeconds
                );
            }
            return;
        }
    }

    const bool bSessionChanged = !bHasLatestSnapshot || !bSameSession;
    const bool bResetInterpolationHistory = bSessionChanged || bCurrentStreamTimedOut;
    if (bSessionChanged)
    {
        PreviousSnapshot = FDroneStateSnapshot();
        bHasPreviousSnapshot = false;
        ActiveSessionId = IncomingSnapshot.SessionId;

        if (bDebugLogging)
        {
            UE_LOG(
                LogDroneStateReceiver,
                Log,
                TEXT("Drone state stream session switched to '%s' at frame=%d t_sim=%.3f."),
                *IncomingSnapshot.SessionId,
                IncomingSnapshot.Frame,
                IncomingSnapshot.SimulationTimeSeconds
            );
        }
    }
    else if (bHasLatestSnapshot && !bResetInterpolationHistory)
    {
        PreviousSnapshot = LatestSnapshot;
        bHasPreviousSnapshot = true;
    }
    else
    {
        PreviousSnapshot = FDroneStateSnapshot();
        bHasPreviousSnapshot = false;
    }

    LatestSnapshot = IncomingSnapshot;
    bHasLatestSnapshot = true;
    LatestFrame = LatestSnapshot.Frame;
    LatestSimulationTimeSeconds = LatestSnapshot.SimulationTimeSeconds;
    LastReceiveWallTimeSeconds = LatestSnapshot.LocalReceiveTimeSeconds;
    LatestPacketAgeSeconds = 0.0;
    bStreamStale = false;
    ++ReceivedPacketCount;
}

void UDroneStateReceiverComponent::UpdateStaleState(const double NowSeconds)
{
    if (!bHasLatestSnapshot)
    {
        bStreamStale = true;
        return;
    }

    LatestPacketAgeSeconds = NowSeconds - LatestSnapshot.LocalReceiveTimeSeconds;
    bStreamStale = LatestPacketAgeSeconds > static_cast<double>(StaleTimeoutSeconds);
}

FDroneStateSnapshot UDroneStateReceiverComponent::BuildInterpolatedSnapshot(const double NowSeconds) const
{
    if (!bHasLatestSnapshot || !IsUsableSnapshot(LatestSnapshot))
    {
        return FDroneStateSnapshot();
    }

    if (!bEnableInterpolation || !bHasPreviousSnapshot || bStreamStale || !IsUsableSnapshot(PreviousSnapshot))
    {
        return LatestSnapshot;
    }

    const double PreviousReceiveTime = PreviousSnapshot.LocalReceiveTimeSeconds;
    const double LatestReceiveTime = LatestSnapshot.LocalReceiveTimeSeconds;
    const double ReceiveDeltaSeconds = LatestReceiveTime - PreviousReceiveTime;
    const double SimulationDeltaSeconds = LatestSnapshot.SimulationTimeSeconds - PreviousSnapshot.SimulationTimeSeconds;
    if (
        !FMath::IsFinite(ReceiveDeltaSeconds) ||
        !FMath::IsFinite(SimulationDeltaSeconds) ||
        ReceiveDeltaSeconds <= UE_SMALL_NUMBER ||
        SimulationDeltaSeconds <= UE_SMALL_NUMBER ||
        ReceiveDeltaSeconds > static_cast<double>(StaleTimeoutSeconds)
    )
    {
        return LatestSnapshot;
    }

    const double RenderTime = NowSeconds - static_cast<double>(InterpolationBackTimeSeconds);
    const double Alpha = FMath::Clamp((RenderTime - PreviousReceiveTime) / ReceiveDeltaSeconds, 0.0, 1.0);
    if (!FMath::IsFinite(Alpha))
    {
        return LatestSnapshot;
    }

    FDroneStateSnapshot Interpolated = LatestSnapshot;
    Interpolated.LocationCm = FMath::Lerp(PreviousSnapshot.LocationCm, LatestSnapshot.LocationCm, Alpha);

    FQuat PreviousQuat = PreviousSnapshot.RotationDeg.Quaternion();
    FQuat LatestQuat = LatestSnapshot.RotationDeg.Quaternion();
    PreviousQuat.Normalize();
    LatestQuat.Normalize();
    Interpolated.RotationDeg = FQuat::Slerp(PreviousQuat, LatestQuat, Alpha).GetNormalized().Rotator();
    Interpolated.RotationDeg.Normalize();
    Interpolated.LinearVelocityCmPerSec = FMath::Lerp(
        PreviousSnapshot.LinearVelocityCmPerSec,
        LatestSnapshot.LinearVelocityCmPerSec,
        Alpha
    );
    Interpolated.AngularVelocityDegPerSec = FMath::Lerp(
        PreviousSnapshot.AngularVelocityDegPerSec,
        LatestSnapshot.AngularVelocityDegPerSec,
        Alpha
    );
    if (!IsUsableSnapshot(Interpolated))
    {
        return LatestSnapshot;
    }
    return Interpolated;
}

void UDroneStateReceiverComponent::ApplyCurrentState(const double NowSeconds)
{
    if (!bHasLatestSnapshot)
    {
        return;
    }

    FDroneStateSnapshot SnapshotToApply = BuildInterpolatedSnapshot(NowSeconds);
    if (!IsUsableSnapshot(SnapshotToApply))
    {
        return;
    }

    AActor* OwnerActor = GetOwner();
    if (!IsValid(OwnerActor))
    {
        return;
    }

    if (ADroneProxy* DroneProxy = Cast<ADroneProxy>(OwnerActor))
    {
        DroneProxy->ApplyExternalState(SnapshotToApply, bStreamStale);
        return;
    }

    OwnerActor->SetActorLocationAndRotation(
        SnapshotToApply.LocationCm,
        SnapshotToApply.RotationDeg,
        false,
        nullptr,
        ETeleportType::TeleportPhysics
    );
}

bool UDroneStateReceiverComponent::IsCurrentStreamTimedOutAt(const double NowSeconds) const
{
    if (!bHasLatestSnapshot || !FMath::IsFinite(NowSeconds) || !FMath::IsFinite(LatestSnapshot.LocalReceiveTimeSeconds))
    {
        return true;
    }

    return (NowSeconds - LatestSnapshot.LocalReceiveTimeSeconds) > static_cast<double>(StaleTimeoutSeconds);
}
