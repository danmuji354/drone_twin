using UnrealBuildTool;
using System.Collections.Generic;

public class unreal_simTarget : TargetRules
{
    public unreal_simTarget(TargetInfo Target) : base(Target)
    {
        Type = TargetType.Game;
        DefaultBuildSettings = BuildSettingsVersion.Latest;
        IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
        ExtraModuleNames.Add("unreal_sim");
    }
}
