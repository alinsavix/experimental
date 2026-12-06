param(
  [ValidateSet("listed", "unlisted")]
  [string]$Channel = "unlisted",
  [switch]$NoInstall
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$credentialsPath = Join-Path $root ".amo-credentials.json"

if (-not (Test-Path -LiteralPath $credentialsPath)) {
  Write-Error @"
Missing $credentialsPath.
Create it once with:
{
  "apiKey": "your AMO API key",
  "apiSecret": "your AMO API secret"
}
"@
  exit 2
}

$credentials = Get-Content -Raw -LiteralPath $credentialsPath | ConvertFrom-Json
if ([string]::IsNullOrWhiteSpace($credentials.apiKey) -or [string]::IsNullOrWhiteSpace($credentials.apiSecret)) {
  Write-Error "Both apiKey and apiSecret are required in $credentialsPath."
  exit 2
}

$env:AMO_API_KEY = $credentials.apiKey
$env:AMO_API_SECRET = $credentials.apiSecret
$env:AMO_CHANNEL = $Channel

Push-Location $root
try {
  if ($NoInstall) {
    npm run sign:extension
  } else {
    npm run sign:extension -- --install
  }
  exit $LASTEXITCODE
} finally {
  Pop-Location
}
