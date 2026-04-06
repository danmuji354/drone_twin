#pragma once

#include "CoreMinimal.h"
#include "DroneStateTypes.h"

class FDroneStateJsonParser
{
public:
    static bool ParsePacket(const FString& JsonPayload, FDroneStateSnapshot& OutSnapshot, FString& OutError);
};
