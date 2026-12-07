<#
.SYNOPSIS
    Removes everything the lab built: the serving project's resources first, then the data project's.

.DESCRIPTION
    The order matters: the serving project reads the data project's state (the bucket and the VM's service
    account), so it has to go while that state still exists.

    Kept: the two projects (with their APIs on), their billing link, and the two state buckets. Together
    they cost nothing; running Terraform again rebuilds the lab. To remove the projects too:
        gcloud projects delete YOUR-SERVING-PROJECT
        gcloud projects delete YOUR-DATA-PROJECT

.EXAMPLE
    .\scripts\teardown.ps1
    .\scripts\teardown.ps1 -AutoApprove
#>
[CmdletBinding()]
param(
    # Skip Terraform's "Do you really want to destroy?" questions
    [switch] $AutoApprove
)

$ErrorActionPreference = 'Stop'
$LabDir = Split-Path -Parent $PSScriptRoot

try {
    # A terminal opened before Terraform was installed may not have it on its PATH yet
    if (-not (Get-Command terraform -ErrorAction SilentlyContinue)) {
        $env:Path += ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
    }
    if (-not (Get-Command terraform -ErrorAction SilentlyContinue)) {
        throw 'Terraform is not installed (see the README: Requirements).'
    }

    foreach ($stack in @('serving', 'data')) {
        Write-Host "`nDestroying terraform/$stack" -ForegroundColor Cyan
        # Without -AutoApprove, Terraform shows what it will delete and waits for "yes"
        $arguments = @("-chdir=$LabDir\terraform\$stack", 'destroy')
        if ($AutoApprove) { $arguments += @('-auto-approve', '-input=false') }
        & terraform @arguments
        if ($LASTEXITCODE -ne 0) { throw "terraform destroy in terraform/$stack failed (exit code $LASTEXITCODE)." }
    }
} catch {
    Write-Host "`nStopped: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}

Write-Host "`nDone. The lab's resources are gone." -ForegroundColor Green
Write-Host '  Kept: both projects, their billing link and the two state buckets (no cost).'
