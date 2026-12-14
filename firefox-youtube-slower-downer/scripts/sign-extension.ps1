param(
  [ValidateSet("listed", "unlisted")]
  [string]$Channel = "unlisted",
  [switch]$NoInstall
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$credentialsPath = Join-Path $root ".amo-credentials.json"
$oldKey = $env:AMO_API_KEY
$oldSecret = $env:AMO_API_SECRET
$oldChannel = $env:AMO_CHANNEL

if (Test-Path -LiteralPath $credentialsPath) {
  $credentials = Get-Content -Raw -LiteralPath $credentialsPath | ConvertFrom-Json
  if ([string]::IsNullOrWhiteSpace($credentials.apiKey) -or [string]::IsNullOrWhiteSpace($credentials.apiSecret)) {
    throw "Both apiKey and apiSecret are required in .amo-credentials.json."
  }
  $env:AMO_API_KEY = $credentials.apiKey
  $env:AMO_API_SECRET = $credentials.apiSecret
}

$env:AMO_CHANNEL = $Channel
Push-Location $root
try {
  if ($NoInstall) {
    npm run sign:extension
  } else {
    npm run sign:extension -- --install
  }
  $result = $LASTEXITCODE
} finally {
  Pop-Location
  $env:AMO_API_KEY = $oldKey
  $env:AMO_API_SECRET = $oldSecret
  $env:AMO_CHANNEL = $oldChannel
}
exit $result
