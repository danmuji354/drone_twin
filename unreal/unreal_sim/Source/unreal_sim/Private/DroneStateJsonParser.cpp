#include "DroneStateJsonParser.h"

#include "Dom/JsonObject.h"
#include "DroneStateTransformUtils.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"

namespace
{
bool IsFiniteVector(const FVector& Value)
{
    return FMath::IsFinite(Value.X) && FMath::IsFinite(Value.Y) && FMath::IsFinite(Value.Z);
}

bool IsFiniteRotator(const FRotator& Value)
{
    return FMath::IsFinite(Value.Roll) && FMath::IsFinite(Value.Pitch) && FMath::IsFinite(Value.Yaw);
}

bool GetRequiredString(
    const TSharedPtr<FJsonObject>& Object,
    const TCHAR* FieldName,
    FString& OutValue,
    FString& OutError
)
{
    if (!Object.IsValid() || !Object->HasTypedField<EJson::String>(FieldName))
    {
        OutError = FString::Printf(TEXT("Missing required string field '%s'."), FieldName);
        return false;
    }

    OutValue = Object->GetStringField(FieldName);
    return true;
}

bool GetRequiredFiniteNumber(
    const TSharedPtr<FJsonObject>& Object,
    const TCHAR* FieldName,
    double& OutValue,
    FString& OutError
)
{
    if (!Object.IsValid() || !Object->TryGetNumberField(FieldName, OutValue) || !FMath::IsFinite(OutValue))
    {
        OutError = FString::Printf(TEXT("Missing or invalid numeric field '%s'."), FieldName);
        return false;
    }

    return true;
}

bool GetRequiredObject(
    const TSharedPtr<FJsonObject>& Object,
    const TCHAR* FieldName,
    TSharedPtr<FJsonObject>& OutObject,
    FString& OutError
)
{
    if (!Object.IsValid() || !Object->HasTypedField<EJson::Object>(FieldName))
    {
        OutError = FString::Printf(TEXT("Missing required object field '%s'."), FieldName);
        return false;
    }

    OutObject = Object->GetObjectField(FieldName);
    if (!OutObject.IsValid())
    {
        OutError = FString::Printf(TEXT("Object field '%s' was invalid."), FieldName);
        return false;
    }

    return true;
}
}

bool FDroneStateJsonParser::ParsePacket(
    const FString& JsonPayload,
    FDroneStateSnapshot& OutSnapshot,
    FString& OutError
)
{
    TSharedPtr<FJsonObject> RootObject;
    const TSharedRef<TJsonReader<>> Reader = TJsonReaderFactory<>::Create(JsonPayload);
    if (!FJsonSerializer::Deserialize(Reader, RootObject) || !RootObject.IsValid())
    {
        OutError = TEXT("Failed to deserialize drone state JSON.");
        return false;
    }

    FString SchemaVersion;
    FString SessionId;
    double SimulationTimeSeconds = 0.0;
    double FrameNumeric = 0.0;
    TSharedPtr<FJsonObject> PoseObject;
    TSharedPtr<FJsonObject> TwistObject;

    if (!GetRequiredString(RootObject, TEXT("schema_version"), SchemaVersion, OutError))
    {
        return false;
    }
    if (!GetRequiredString(RootObject, TEXT("session_id"), SessionId, OutError))
    {
        return false;
    }
    if (SessionId.IsEmpty())
    {
        OutError = TEXT("session_id must be non-empty.");
        return false;
    }
    if (!GetRequiredFiniteNumber(RootObject, TEXT("t_sim"), SimulationTimeSeconds, OutError))
    {
        return false;
    }
    if (!GetRequiredFiniteNumber(RootObject, TEXT("frame"), FrameNumeric, OutError))
    {
        return false;
    }
    if (!GetRequiredObject(RootObject, TEXT("pose"), PoseObject, OutError))
    {
        return false;
    }
    if (!GetRequiredObject(RootObject, TEXT("twist"), TwistObject, OutError))
    {
        return false;
    }

    if (SimulationTimeSeconds < 0.0)
    {
        OutError = TEXT("t_sim must be non-negative.");
        return false;
    }

    const double RoundedFrame = FMath::RoundToDouble(FrameNumeric);
    if (
        RoundedFrame < 0.0 ||
        RoundedFrame > static_cast<double>(MAX_int32) ||
        !FMath::IsNearlyEqual(FrameNumeric, RoundedFrame)
    )
    {
        OutError = TEXT("frame must be a non-negative integer value.");
        return false;
    }

    double X = 0.0;
    double Y = 0.0;
    double Z = 0.0;
    double Roll = 0.0;
    double Pitch = 0.0;
    double Yaw = 0.0;
    if (!GetRequiredFiniteNumber(PoseObject, TEXT("x"), X, OutError) ||
        !GetRequiredFiniteNumber(PoseObject, TEXT("y"), Y, OutError) ||
        !GetRequiredFiniteNumber(PoseObject, TEXT("z"), Z, OutError) ||
        !GetRequiredFiniteNumber(PoseObject, TEXT("roll"), Roll, OutError) ||
        !GetRequiredFiniteNumber(PoseObject, TEXT("pitch"), Pitch, OutError) ||
        !GetRequiredFiniteNumber(PoseObject, TEXT("yaw"), Yaw, OutError))
    {
        return false;
    }

    double VX = 0.0;
    double VY = 0.0;
    double VZ = 0.0;
    double P = 0.0;
    double Q = 0.0;
    double R = 0.0;
    if (!GetRequiredFiniteNumber(TwistObject, TEXT("vx"), VX, OutError) ||
        !GetRequiredFiniteNumber(TwistObject, TEXT("vy"), VY, OutError) ||
        !GetRequiredFiniteNumber(TwistObject, TEXT("vz"), VZ, OutError) ||
        !GetRequiredFiniteNumber(TwistObject, TEXT("p"), P, OutError) ||
        !GetRequiredFiniteNumber(TwistObject, TEXT("q"), Q, OutError) ||
        !GetRequiredFiniteNumber(TwistObject, TEXT("r"), R, OutError))
    {
        return false;
    }

    OutSnapshot = FDroneStateSnapshot();
    OutSnapshot.bIsValid = true;
    OutSnapshot.SchemaVersion = SchemaVersion;
    OutSnapshot.SessionId = SessionId;
    OutSnapshot.SimulationTimeSeconds = SimulationTimeSeconds;
    OutSnapshot.Frame = static_cast<int32>(RoundedFrame);
    OutSnapshot.LocationCm = FDroneStateTransformUtils::SimPositionMetersToUnrealCm(X, Y, Z);
    OutSnapshot.RotationDeg = FDroneStateTransformUtils::SimEulerRadiansToUnrealRotator(Roll, Pitch, Yaw);
    OutSnapshot.LinearVelocityCmPerSec = FDroneStateTransformUtils::SimLinearVelocityToUnrealCmPerSec(VX, VY, VZ);
    OutSnapshot.AngularVelocityDegPerSec = FDroneStateTransformUtils::SimAngularVelocityToUnrealDegPerSec(P, Q, R);
    OutSnapshot.RotationDeg.Normalize();

    if (
        !IsFiniteVector(OutSnapshot.LocationCm) ||
        !IsFiniteRotator(OutSnapshot.RotationDeg) ||
        !IsFiniteVector(OutSnapshot.LinearVelocityCmPerSec) ||
        !IsFiniteVector(OutSnapshot.AngularVelocityDegPerSec)
    )
    {
        OutError = TEXT("Packet produced an invalid Unreal-space transform or velocity.");
        return false;
    }

    if (RootObject->HasTypedField<EJson::Object>(TEXT("health")))
    {
        const TSharedPtr<FJsonObject> HealthObject = RootObject->GetObjectField(TEXT("health"));
        double Lambda1 = 0.0;
        double Lambda2 = 0.0;
        double Lambda3 = 0.0;
        double Lambda4 = 0.0;
        if (!GetRequiredFiniteNumber(HealthObject, TEXT("lambda_1"), Lambda1, OutError) ||
            !GetRequiredFiniteNumber(HealthObject, TEXT("lambda_2"), Lambda2, OutError) ||
            !GetRequiredFiniteNumber(HealthObject, TEXT("lambda_3"), Lambda3, OutError) ||
            !GetRequiredFiniteNumber(HealthObject, TEXT("lambda_4"), Lambda4, OutError))
        {
            return false;
        }
        OutSnapshot.Health.bIsValid = true;
        OutSnapshot.Health.Lambda1 = static_cast<float>(Lambda1);
        OutSnapshot.Health.Lambda2 = static_cast<float>(Lambda2);
        OutSnapshot.Health.Lambda3 = static_cast<float>(Lambda3);
        OutSnapshot.Health.Lambda4 = static_cast<float>(Lambda4);
    }

    if (RootObject->HasTypedField<EJson::Object>(TEXT("bias")))
    {
        const TSharedPtr<FJsonObject> BiasObject = RootObject->GetObjectField(TEXT("bias"));
        double DPhi = 0.0;
        double DTheta = 0.0;
        if (!GetRequiredFiniteNumber(BiasObject, TEXT("d_phi"), DPhi, OutError) ||
            !GetRequiredFiniteNumber(BiasObject, TEXT("d_theta"), DTheta, OutError))
        {
            return false;
        }
        OutSnapshot.Bias.bIsValid = true;
        OutSnapshot.Bias.DPhi = static_cast<float>(DPhi);
        OutSnapshot.Bias.DTheta = static_cast<float>(DTheta);
    }

    return true;
}
