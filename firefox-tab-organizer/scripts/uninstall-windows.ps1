[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
& node (Join-Path $Root "scripts\uninstall-native-host.mjs") @args
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
