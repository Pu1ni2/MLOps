<#
.SYNOPSIS
    Gets both Lab 6 projects ready for Terraform: the serving project, billing on both projects,
    the APIs Terraform needs to start, Compute Engine without its open default network, and a
    bucket in each project for Terraform's state.

.DESCRIPTION
    Terraform keeps its state, the record of everything it built, in a Cloud Storage bucket.
    That bucket must exist before Terraform's first run, so this script makes it, together with
    the projects and their billing. Everything else in the lab is built by Terraform.

    Switching on Compute Engine makes a network called "default" whose firewall lets anyone on
    the internet try SSH. The lab builds its own private network, so the script deletes it.

    Safe to run again: every step checks first and skips what is already done.

.EXAMPLE
    .\scripts\bootstrap.ps1 -DataProject lab6-123456 -ServingProject lab6-serving-123456
#>
[CmdletBinding()]
param(
    # The data project (VM, bucket, Airflow). It must already exist.
    [Parameter(Mandatory = $true)] [string] $DataProject,

    # The serving project (Artifact Registry, Cloud Run). Created here if it does not exist.
    [Parameter(Mandatory = $true)] [string] $ServingProject,

    # Your billing account ID. Leave it out when you have exactly one open billing account.
    [string] $BillingAccount,

    # The region for the state buckets, the same as the rest of the lab.
    [string] $Region = 'us-east1'
)

$ErrorActionPreference = 'Stop'

# Terraform switches on every other API itself, but it needs these three to start.
$BootstrapApis = @(
    'serviceusage.googleapis.com',          # switching APIs on and off
    'cloudresourcemanager.googleapis.com',  # reading projects and their permissions
    'storage.googleapis.com'                # the state bucket
)

function Invoke-Gcloud {
    # Runs gcloud and returns Ok plus its normal output lines. gcloud prints progress on the
    # error stream, so only the exit code decides whether it worked. A failure stops the
    # script, unless -AllowFailure is given (used for "does this exist yet?" checks).
    param(
        [Parameter(Mandatory = $true)] [string[]] $Arguments,
        [switch] $AllowFailure
    )
    $saved = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $all = @(& gcloud @Arguments 2>&1)
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $saved
    }
    $result = [pscustomobject]@{
        Ok  = ($code -eq 0)
        Out = @($all | Where-Object { $_ -isnot [System.Management.Automation.ErrorRecord] } | ForEach-Object { "$_" })
        Err = @($all | Where-Object { $_ -is [System.Management.Automation.ErrorRecord] } | ForEach-Object { "$_" })
    }
    if (-not $result.Ok -and -not $AllowFailure) {
        $result.Err | ForEach-Object { Write-Host "    $_" -ForegroundColor Red }
        throw "gcloud $($Arguments -join ' ') failed."
    }
    return $result
}

function Test-DefaultNetwork([string] $Project) {
    return (Invoke-Gcloud @('compute', 'networks', 'describe', 'default', "--project=$Project", '--format=value(name)') -AllowFailure).Ok
}

function Write-Step([string] $Text) { Write-Host "`n$Text" -ForegroundColor Cyan }
function Write-Done([string] $Text) { Write-Host "    $Text" }

try {
    # 1. Make sure every command lands in the lab, never in your team's project.
    Write-Step '[1/8] Checking the gcloud profile'
    $activeProfile = (Invoke-Gcloud @('config', 'configurations', 'list', '--filter=is_active=true', '--format=value(name)')).Out | Select-Object -First 1
    if ($activeProfile -ne 'lab6') {
        throw "The active gcloud profile is '$activeProfile', not 'lab6'. Run: gcloud config configurations activate lab6"
    }
    $account = (Invoke-Gcloud @('config', 'get-value', 'account')).Out | Select-Object -First 1
    if (-not $account) {
        throw 'The lab6 profile has no account. Run: gcloud config set account YOUR-UNIVERSITY-EMAIL'
    }
    Write-Done "Profile lab6, signed in as $account"

    # 2. The wallet that pays for both projects.
    Write-Step '[2/8] Finding your billing account'
    if (-not $BillingAccount) {
        $open = @((Invoke-Gcloud @('billing', 'accounts', 'list', '--filter=open=true', '--format=value(name)')).Out | Where-Object { $_ })
        if ($open.Count -ne 1) {
            throw "Found $($open.Count) open billing accounts. Pick one and pass it as -BillingAccount YOUR-BILLING-ACCOUNT-ID"
        }
        $BillingAccount = $open[0] -replace '^billingAccounts/', ''
    }
    $billingName = (Invoke-Gcloud @('billing', 'accounts', 'describe', $BillingAccount, '--format=value(displayName)')).Out | Select-Object -First 1
    Write-Done "Using '$billingName'"

    # 3. The two projects: the data project already exists; the serving project is made here.
    Write-Step '[3/8] Checking the two projects'
    if (-not (Invoke-Gcloud @('projects', 'describe', $DataProject, '--format=value(projectId)') -AllowFailure).Ok) {
        throw "Cannot find the data project '$DataProject'. Copy its ID from the Console's project picker."
    }
    Write-Done "Data project $DataProject found"
    if ((Invoke-Gcloud @('projects', 'describe', $ServingProject, '--format=value(projectId)') -AllowFailure).Ok) {
        Write-Done "Serving project $ServingProject found"
    } else {
        Write-Done "Creating the serving project $ServingProject (about a minute)..."
        Invoke-Gcloud @('projects', 'create', $ServingProject, '--name=Lab6 serving') | Out-Null
        Write-Done "Created $ServingProject"
    }

    # 4. Link both projects to the wallet. A project linked to another wallet is left alone.
    Write-Step '[4/8] Linking both projects to the billing account'
    foreach ($project in @($DataProject, $ServingProject)) {
        $linked = (Invoke-Gcloud @('billing', 'projects', 'describe', $project, '--format=value(billingAccountName)')).Out | Select-Object -First 1
        if ($linked -eq "billingAccounts/$BillingAccount") {
            Write-Done "$project is already linked"
        } elseif ($linked) {
            throw "$project is linked to a different billing account. The script will not move it; check it in the Console."
        } else {
            Invoke-Gcloud @('billing', 'projects', 'link', $project, "--billing-account=$BillingAccount") | Out-Null
            Write-Done "$project is now linked"
        }
    }

    # 5. The three APIs Terraform needs before it can switch on the rest.
    Write-Step '[5/8] Switching on the APIs Terraform needs to start'
    foreach ($project in @($DataProject, $ServingProject)) {
        Invoke-Gcloud (@('services', 'enable') + $BootstrapApis + "--project=$project") | Out-Null
        Write-Done "$project : serviceusage, cloudresourcemanager, storage"
    }

    # 6. Compute Engine for the VM. Switching it on also makes a network called "default" with four
    #    firewall rules; one lets the whole internet try SSH. The lab builds its own private network,
    #    so the default one goes. Google adds it a few seconds after the API is on, so wait for it.
    Write-Step '[6/8] Switching on Compute Engine in the data project'
    $computeOn = @((Invoke-Gcloud @('services', 'list', '--enabled', "--project=$DataProject",
        '--filter=config.name=compute.googleapis.com', '--format=value(config.name)')).Out | Where-Object { $_ }).Count -gt 0
    if ($computeOn) {
        Write-Done "$DataProject : Compute Engine was already on"
    } else {
        Write-Done 'Switching on compute.googleapis.com (about a minute)...'
        Invoke-Gcloud @('services', 'enable', 'compute.googleapis.com', "--project=$DataProject") | Out-Null
        # Wait (up to three minutes) for Google to add the default network, so step 7 can remove it.
        for ($i = 0; $i -lt 18 -and -not (Test-DefaultNetwork $DataProject); $i++) { Start-Sleep -Seconds 10 }
        Write-Done "$DataProject : Compute Engine is on"
    }

    # 7. Remove the default network: its firewall rules first, then the network and its subnets.
    #    While Google finishes switching on Compute Engine it can add the network back once, so after
    #    deleting it the script waits a minute and looks again (at most three rounds).
    Write-Step '[7/8] Removing the open default network'
    for ($round = 1; $round -le 3; $round++) {
        $rules = @((Invoke-Gcloud @('compute', 'firewall-rules', 'list', "--project=$DataProject",
            '--filter=network~/networks/default$', '--format=value(name)')).Out | Where-Object { $_ })
        if ($rules.Count -gt 0) {
            Invoke-Gcloud (@('compute', 'firewall-rules', 'delete') + $rules + @("--project=$DataProject", '--quiet')) | Out-Null
            Write-Done "Deleted the firewall rules $($rules -join ', ')"
        }
        if (-not (Test-DefaultNetwork $DataProject)) { break }
        Write-Done 'Deleting the default network (about a minute)...'
        Invoke-Gcloud @('compute', 'networks', 'delete', 'default', "--project=$DataProject", '--quiet') | Out-Null
        Write-Done 'Deleted the default network; checking again in a minute'
        Start-Sleep -Seconds 60
    }
    if (Test-DefaultNetwork $DataProject) {
        throw 'The default network keeps coming back. Wait a few minutes, then run the script again.'
    }
    Write-Done 'No default network left'

    # 8. One state bucket per project: private, in the lab's region, keeping every old version.
    Write-Step '[8/8] Making a state bucket in each project'
    foreach ($project in @($DataProject, $ServingProject)) {
        $bucket = "gs://$project-tfstate"
        if ((Invoke-Gcloud @('storage', 'buckets', 'describe', $bucket, '--format=value(name)') -AllowFailure).Ok) {
            Write-Done "$bucket already exists"
        } else {
            Invoke-Gcloud @('storage', 'buckets', 'create', $bucket, "--project=$project", "--location=$Region",
                '--uniform-bucket-level-access', '--public-access-prevention') | Out-Null
            Write-Done "Created $bucket"
        }
        Invoke-Gcloud @('storage', 'buckets', 'update', $bucket, '--versioning') | Out-Null
        Write-Done "$bucket keeps every old version of the state"
    }

    # Short gcloud commands now land in the data project by default.
    Invoke-Gcloud @('config', 'set', 'project', $DataProject) | Out-Null
} catch {
    Write-Host "`nStopped: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}

Write-Host "`nDone. Terraform can take over from here." -ForegroundColor Green
Write-Host "  Billing account : $billingName"
Write-Host "  Data project    : $DataProject  (state: gs://$DataProject-tfstate)"
Write-Host "  Serving project : $ServingProject  (state: gs://$ServingProject-tfstate)"
Write-Host "  Default project : $DataProject (for short gcloud commands)"
Write-Host "  Cost so far     : about `$0 (empty projects and two tiny buckets)"
