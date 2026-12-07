<#
.SYNOPSIS
    Builds the penguin API image (the FastAPI lab), pushes it to Artifact Registry in the serving project,
    and uploads its model to the data bucket, where Cloud Run reads it.

.DESCRIPTION
    The image is the FastAPI lab's "api" stage, whose build trains the model into /app/models. The script
    copies that model out of the image into models/ (git ignores it) and uploads it to
    gs://<data project>-data/models/. Cloud Run mounts the bucket and serves the model from there.

    Run it once the registry exists:
        terraform -chdir=terraform/serving apply -target=google_artifact_registry_repository.images

.EXAMPLE
    .\scripts\push_image.ps1 -ServingProject lab6-serving-123456 -DataProject lab6-123456
#>
[CmdletBinding()]
param(
    # The serving project, with the registry (terraform/serving)
    [Parameter(Mandatory = $true)] [string] $ServingProject,

    # The data project, with the data bucket (terraform/data)
    [Parameter(Mandatory = $true)] [string] $DataProject,

    # The image tag: the same as image_tag in terraform/serving (a new tag deploys a new image)
    [string] $Tag = 'v1',

    [string] $Region = 'us-east1'
)

$ErrorActionPreference = 'Stop'

$LabDir    = Split-Path -Parent $PSScriptRoot
$ApiLab    = (Resolve-Path (Join-Path $LabDir '..\..\API_Labs\FastAPI')).Path
$Registry  = "$Region-docker.pkg.dev"
$Image     = "$Registry/$ServingProject/penguin/penguin-api:$Tag"
$ModelsDir = Join-Path $LabDir 'models'
$Bucket    = "gs://$DataProject-data"

function Invoke-Tool {
    # Runs docker or gcloud and shows their output. Both print progress on the error stream, so only the
    # exit code decides whether it worked.
    param([Parameter(Mandatory = $true)] [string] $Tool, [Parameter(Mandatory = $true)] [string[]] $Arguments)
    $saved = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $Tool @Arguments 2>&1 | ForEach-Object { Write-Host "    $_" }
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $saved
    }
    if ($code -ne 0) { throw "$Tool $($Arguments -join ' ') failed (exit code $code)." }
}

function Write-Step([string] $Text) { Write-Host "`n$Text" -ForegroundColor Cyan }
function Write-Done([string] $Text) { Write-Host "    $Text" }

try {
    Write-Step '[1/5] Checking the registry exists'
    $saved = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & gcloud artifacts repositories describe penguin "--location=$Region" "--project=$ServingProject" --format="value(name)" 2>&1 | Out-Null
    $found = ($LASTEXITCODE -eq 0); $ErrorActionPreference = $saved
    if (-not $found) {
        throw 'No registry yet. Run: terraform -chdir=terraform/serving apply -target=google_artifact_registry_repository.images'
    }
    Write-Done "$Registry/$ServingProject/penguin"

    Write-Step "[2/5] Building the API image from $ApiLab (it trains the model; a few minutes the first time)"
    # --provenance=false: one image manifest, without an untagged attestation beside it that the registry's
    # cleanup policy would later delete
    Invoke-Tool docker @('build', '--target', 'api', '--provenance=false', '--tag', $Image, $ApiLab)

    Write-Step '[3/5] Copying the trained model out of the image into models/'
    if (Test-Path $ModelsDir) { Remove-Item -Recurse -Force $ModelsDir }
    New-Item -ItemType Directory -Path $ModelsDir | Out-Null
    $container = (& docker create $Image | Select-Object -Last 1)
    if ($LASTEXITCODE -ne 0 -or -not $container) { throw "docker create $Image failed." }
    try {
        Invoke-Tool docker @('cp', "$($container.Trim()):/app/models/.", $ModelsDir)
    } finally {
        & docker rm $container.Trim() | Out-Null
    }
    $card = Get-Content (Join-Path $ModelsDir 'model_card.json') -Raw | ConvertFrom-Json
    Write-Done "Model version $($card.version), trained $($card.trained_at)"

    Write-Step '[4/5] Pushing the image to Artifact Registry'
    # Lets docker log in to the registry with your gcloud login (no password or key file)
    Invoke-Tool gcloud @('auth', 'configure-docker', $Registry, '--quiet')
    Invoke-Tool docker @('push', $Image)

    Write-Step "[5/5] Uploading the model to $Bucket/models/"
    # The model first, then its card: an API instance starting in between refuses a model that doesn't match
    # its card, instead of serving it
    Invoke-Tool gcloud @('storage', 'cp', (Join-Path $ModelsDir 'model.skops'), "$Bucket/models/model.skops")
    Invoke-Tool gcloud @('storage', 'cp', (Join-Path $ModelsDir 'model_card.json'), "$Bucket/models/model_card.json")
} catch {
    Write-Host "`nStopped: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}

Write-Host "`nDone." -ForegroundColor Green
Write-Host "  Image : $Image"
Write-Host "  Model : $Bucket/models/ (version $($card.version))"
Write-Host '  Next  : terraform -chdir=terraform/serving apply'
