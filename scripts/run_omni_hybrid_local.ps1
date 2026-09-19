[CmdletBinding()]
param(
    [ValidateSet("phase1", "phase2")]
    [string]$Phase = "phase1",

    [ValidateSet("CTH_R1", "CTH_R2", "CTH_R3", "CTH_R4", "CXR_R1", "CXR_R2", "CXR_R3", "CXR_R4")]
    [string[]]$Selections = @("CTH_R1", "CTH_R2", "CTH_R3", "CTH_R4", "CXR_R1", "CXR_R2", "CXR_R3", "CXR_R4"),

    [string]$ConfigPath = "configs\omni_radiology_deepseek_v4pro_gmicloud_4m_total.json",
    [string]$OutputBase = "omni_4m_total_campaign",
    [ValidateRange(1, 100)]
    [int]$MaxUnderfillResumes = 25,
    [ValidateRange(1, 1000)]
    [int]$MaxTransientResumes = 100,
    [ValidateRange(0, 1000000)]
    [int]$MaxProviderWaits = 0,
    [switch]$RunAll,
    [switch]$ConfirmPaidRun
)

$ErrorActionPreference = "Stop"
# Upstream GEPA writes model-proposed prompts to text logs. Force UTF-8 so
# valid Unicode (for example zero-width characters or medical symbols) cannot
# crash a Windows run under the legacy CP-1252 locale.
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$python = Join-Path $projectRoot ".venv-omni-local\Scripts\python.exe"
# NLTK's import-security guard treats every package below the current working
# directory as a potential local shadow. Because this project's venv lives
# inside the repository, run Python from an unrelated temporary directory.
# All inputs and outputs below are already resolved to absolute paths.
$safeRunCwd = Join-Path ([IO.Path]::GetTempPath()) "radiology-omni-safe-cwd"
New-Item -ItemType Directory -Path $safeRunCwd -Force | Out-Null
Set-Location -LiteralPath $safeRunCwd
$config = if ([IO.Path]::IsPathRooted($ConfigPath)) {
    [IO.Path]::GetFullPath($ConfigPath)
} else {
    [IO.Path]::GetFullPath((Join-Path $projectRoot $ConfigPath))
}
$dataset = Join-Path $projectRoot "dataset_jsonl"

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Missing .venv-omni-local. Create it and install requirements-omni-local.txt first."
}
if (-not (Test-Path -LiteralPath $config -PathType Leaf)) {
    throw "Configuration file is missing: $config"
}
if (-not $ConfirmPaidRun) {
    throw "Paid execution is disabled. Review the plan, then pass -ConfirmPaidRun explicitly."
}
if ([string]::IsNullOrWhiteSpace($env:OPENROUTER_API_KEY)) {
    throw "OPENROUTER_API_KEY is not set in this PowerShell session."
}
$resolvedOutputBase = if ([IO.Path]::IsPathRooted($OutputBase)) {
    [IO.Path]::GetFullPath($OutputBase)
} else {
    [IO.Path]::GetFullPath((Join-Path $projectRoot $OutputBase))
}
New-Item -ItemType Directory -Path $resolvedOutputBase -Force | Out-Null

$configDocument = Get-Content -Raw -LiteralPath $config | ConvertFrom-Json
$campaignTokenCap = [int64]$configDocument.budget.campaign_tokens
$campaignUsdCap = [decimal]$configDocument.budget.campaign_usd
$perSelectionTokenCap = [int64]$configDocument.budget.per_selection_tokens
$perSelectionUsdCap = [decimal]$configDocument.budget.per_selection_usd
$stageTokenCap = [int64]$configDocument.budget.per_engine_stage_tokens
$stageUsdCap = [decimal]$configDocument.budget.per_engine_stage_usd
$minimumStageTokens = [int64]$configDocument.budget.minimum_stage_tokens
$phase1EngineCount = [int]$configDocument.budget.phase1_engine_count
$continuationStageCount = [int]$configDocument.budget.continuation_stage_count
if ($stageTokenCap -le 0 -or $stageUsdCap -le 0) {
    throw "The per-stage token and USD caps must be positive."
}
if ($minimumStageTokens -le 0 -or $minimumStageTokens -gt $stageTokenCap) {
    throw "The configured minimum stage-token requirement is invalid."
}
if ($phase1EngineCount -ne 3 -or $continuationStageCount -ne 1) {
    throw "This controller requires the fixed Omni topology: three Phase-1 engines and one continuation."
}
$configuredSelectionCount = @($configDocument.selections).Count
$allStageCount = $phase1EngineCount + $continuationStageCount
if ($configuredSelectionCount -ne 8) {
    throw "The matched campaign requires exactly eight configured selections; found $configuredSelectionCount."
}
if ($stageTokenCap * $allStageCount -ne $perSelectionTokenCap) {
    throw "Per-selection token allocation does not equal its four stage caps."
}
if ($perSelectionTokenCap * $configuredSelectionCount -ne $campaignTokenCap) {
    throw "Configured selection allocations do not equal the campaign token cap."
}
if ($stageUsdCap * $allStageCount -ne $perSelectionUsdCap) {
    throw "Per-selection USD allocation does not equal its four stage caps."
}
if ($perSelectionUsdCap * $configuredSelectionCount -ne $campaignUsdCap) {
    throw "Configured selection allocations do not equal the campaign USD cap."
}

$targets = if ($RunAll) { @($Selections) } else { @($Selections[0]) }
$phaseStageCount = if ($Phase -eq "phase1") { $phase1EngineCount } else { $continuationStageCount }
$phaseTokens = [int64]$phaseStageCount * $stageTokenCap
$phaseUsd = [decimal]$phaseStageCount * $stageUsdCap

Write-Host "Omni $Phase controller"
Write-Host "Phase: $Phase"
Write-Host "Selections: $($targets -join ', ')"
Write-Host "Configuration: $config"
Write-Host "Complete campaign hard cap: $campaignTokenCap tokens / `$$campaignUsdCap"
Write-Host "Maximum per selected item in this command: $phaseTokens tokens / `$$phaseUsd"
Write-Host "Required completion band for every optimizer stage: $minimumStageTokens-$stageTokenCap tokens"
if ($Phase -eq "phase1") {
    Write-Host "Engines run serially. Phase 1 uses stemmed ROUGE-L only; GREEN is not loaded or called."
} else {
    Write-Host "Phase 2 runs only the verified composite winner as one fresh continuation."
}

function Get-ChargedSelectionTokens {
    param([string]$SelectionRoot)
    $total = [int64]0
    foreach ($ledgerPath in @(Get-ChildItem -LiteralPath $SelectionRoot -Recurse -Filter "ledger.json" -File -ErrorAction SilentlyContinue)) {
        $ledger = Get-Content -Raw -LiteralPath $ledgerPath.FullName | ConvertFrom-Json
        $total += [int64]$ledger.used_tokens
        foreach ($reservation in @($ledger.reservations)) {
            $total += [int64]$reservation.reserved_tokens
        }
    }
    return $total
}

function Test-ConfiguredProviderActive {
    $modelId = [string]$configDocument.model.model
    $providerName = [string]$configDocument.model.provider
    $baseUrl = ([string]$configDocument.model.base_url).TrimEnd('/')
    try {
        $metadata = Invoke-RestMethod `
            -Method Get `
            -Uri "$baseUrl/models/$modelId/endpoints" `
            -TimeoutSec 60
        $matches = @(
            $metadata.data.endpoints |
                Where-Object { $_.provider_name -eq $providerName }
        )
        return (
            $matches.Count -eq 1 -and
            [int]$matches[0].status -eq 0
        )
    } catch {
        return $false
    }
}

function Test-CompletedPhase2Selection {
    param(
        [Parameter(Mandatory)][string]$Selection,
        [Parameter(Mandatory)][string]$SelectionRoot
    )

    $final = Join-Path $SelectionRoot "omni_4m_outputs\$Selection\optimized_omni_prompt_$Selection.txt"
    $auditPath = Join-Path $SelectionRoot "budget_audit.json"
    if (-not (Test-Path -LiteralPath $final -PathType Leaf) -or
        -not (Test-Path -LiteralPath $auditPath -PathType Leaf) -or
        (Get-Item -LiteralPath $final).Length -le 0) {
        return $false
    }
    try {
        $audit = Get-Content -Raw -LiteralPath $auditPath | ConvertFrom-Json
        return (
            [bool]$audit.within_budget -and
            [bool]$audit.within_required_token_band -and
            [bool]$audit.topology_complete -and
            [int]$audit.stage_ledgers -eq 4 -and
            @($audit.stage_token_usage).Count -eq 4
        )
    } catch {
        return $false
    }
}

foreach ($selection in $targets) {
    $outputRoot = Join-Path $resolvedOutputBase $selection
    Write-Host ""
    Write-Host "=== $Phase $selection ==="

    if (
        $Phase -eq "phase2" -and
        (Test-CompletedPhase2Selection -Selection $selection -SelectionRoot $outputRoot)
    ) {
        Write-Host "PHASE2_RESUME_SKIP selection=$selection reason=validated_complete_artifacts"
        continue
    }

    & $python -m radiology_omni plan `
        --workspace-root $projectRoot `
        --dataset-root $dataset `
        --config $config `
        --selections $selection
    if ($LASTEXITCODE -ne 0) {
        throw "Plan validation failed for $selection."
    }

    if ($Phase -eq "phase1") {
        $arguments = @(
            "-u", "-m", "radiology_omni", $Phase,
            "--workspace-root", $projectRoot,
            "--dataset-root", $dataset,
            "--config", $config,
            "--output-root", $outputRoot,
            "--confirm-paid-run",
            "--selections", $selection,
            "--serial-phase1"
        )
    } else {
        $phase2Entry = Join-Path $projectRoot "scripts\run_omni_phase2_selection.py"
        $arguments = @(
            "-u", $phase2Entry,
            "--workspace-root", $projectRoot,
            "--dataset-root", $dataset,
            "--config", $config,
            "--output-root", $outputRoot,
            "--selection", $selection,
            "--confirm-paid-run"
        )
    }
    $resumeAttempt = 0
    $transientResumeCount = 0
    $awaitingProviderRecovery = $false
    $providerRecoveryResumeCount = 0
    while ($true) {
        $waitedForProvider = $false
        while (-not (Test-ConfiguredProviderActive)) {
            $waitedForProvider = $true
            $providerRecoveryResumeCount += 1
            if ($MaxProviderWaits -gt 0 -and $providerRecoveryResumeCount -gt $MaxProviderWaits) {
                throw "Provider-recovery retry limit reached for $selection after $providerRecoveryResumeCount attempts."
            }
            $providerLimitLabel = if ($MaxProviderWaits -eq 0) { "unbounded" } else { [string]$MaxProviderWaits }
            Write-Host (
                "PROVIDER_INACTIVE_WAIT selection={0} provider={1} attempt={2}/{3}" -f
                $selection,
                $configDocument.model.provider,
                $providerRecoveryResumeCount,
                $providerLimitLabel
            )
            Start-Sleep -Seconds 15
        }
        if ($waitedForProvider) {
            $awaitingProviderRecovery = $true
        }
        $resumeAttempt += 1
        $tokensBefore = Get-ChargedSelectionTokens -SelectionRoot $outputRoot
        $attemptStartedUtc = [DateTime]::UtcNow
        & $python @arguments
        if ($LASTEXITCODE -eq 0) {
            break
        }

        $tokensAfter = Get-ChargedSelectionTokens -SelectionRoot $outputRoot
        $freshUnderfillAudits = @(
            Get-ChildItem -LiteralPath $outputRoot -Recurse -Filter "stage_audit.json" -File -ErrorAction SilentlyContinue |
                Where-Object { $_.LastWriteTimeUtc -ge $attemptStartedUtc } |
                ForEach-Object {
                    $row = Get-Content -Raw -LiteralPath $_.FullName | ConvertFrom-Json
                    if ($row.within_required_token_band -eq $false) {
                        [PSCustomObject]@{ Path = $_.FullName; Audit = $row }
                    }
                }
        )
        $freshTransientForfeits = @(
            Get-ChildItem -LiteralPath $outputRoot -Recurse -Filter "usage.jsonl" -File -ErrorAction SilentlyContinue |
                Where-Object { $_.LastWriteTimeUtc -ge $attemptStartedUtc } |
                ForEach-Object {
                    foreach ($line in @(Get-Content -LiteralPath $_.FullName -ErrorAction SilentlyContinue)) {
                        try {
                            $row = $line | ConvertFrom-Json
                            $eventUtc = [DateTimeOffset]::Parse([string]$row.timestamp).UtcDateTime
                            if (
                                $eventUtc -ge $attemptStartedUtc -and
                                $row.status -eq "forfeited" -and
                                $row.reason -eq "OpenRouterTransportError"
                            ) {
                                [PSCustomObject]@{ Path = $_.FullName; Event = $row }
                            }
                        } catch {
                            # Ignore a concurrently appended partial line; the
                            # next controller attempt will read the completed event.
                        }
                    }
                }
        )
        if (
            $freshUnderfillAudits.Count -eq 0 -and
            $freshTransientForfeits.Count -eq 0 -and
            $awaitingProviderRecovery -and
            $tokensAfter -eq $tokensBefore
        ) {
            $providerRecoveryResumeCount += 1
            if ($MaxProviderWaits -gt 0 -and $providerRecoveryResumeCount -gt $MaxProviderWaits) {
                throw "Provider-recovery retry limit reached for $selection after $providerRecoveryResumeCount attempts."
            }
            $providerLimitLabel = if ($MaxProviderWaits -eq 0) { "unbounded" } else { [string]$MaxProviderWaits }
            Write-Host (
                "PROVIDER_RECOVERY_WAIT selection={0} charged_tokens={1} attempt={2}/{3}" -f
                $selection,
                $tokensAfter,
                $providerRecoveryResumeCount,
                $providerLimitLabel
            )
            Start-Sleep -Seconds 15
            continue
        }
        if ($freshUnderfillAudits.Count -eq 0 -and $freshTransientForfeits.Count -eq 0) {
            throw "$Phase failed for $selection for a reason other than a verified underfilled stage or transport failure. Inspect the emitted error before resuming."
        }
        if ($tokensAfter -le $tokensBefore) {
            throw "Retryable stage failure made no ledger progress for $selection ($tokensAfter tokens). Automatic retry stopped to avoid an infinite loop."
        }
        if ($freshTransientForfeits.Count -gt 0) {
            $transientResumeCount += 1
            $awaitingProviderRecovery = $true
            if ($transientResumeCount -gt $MaxTransientResumes) {
                throw "Transport-resume limit reached for $selection after $transientResumeCount transient failures."
            }
            foreach ($forfeit in $freshTransientForfeits) {
                Write-Host (
                    "TRANSIENT_RESUME selection={0} engine={1} charged_tokens={2} reason={3} attempt={4}/{5}" -f
                    $selection,
                    $forfeit.Event.ledger,
                    $forfeit.Event.total_tokens,
                    $forfeit.Event.reason,
                    $transientResumeCount,
                    $MaxTransientResumes
                )
            }
            continue
        }
        if ($resumeAttempt -ge $MaxUnderfillResumes) {
            throw "Underfilled-stage resume limit reached for $selection after $resumeAttempt attempts."
        }
        foreach ($underfill in $freshUnderfillAudits) {
            Write-Host (
                "UNDERFILL_RESUME selection={0} engine={1} tokens={2}/{3} attempt={4}/{5}" -f
                $selection,
                $underfill.Audit.engine,
                $underfill.Audit.used_or_conservatively_reserved_tokens,
                $minimumStageTokens,
                $resumeAttempt,
                $MaxUnderfillResumes
            )
        }
    }

    $auditName = if ($Phase -eq "phase1") { "phase1_budget_audit.json" } else { "budget_audit.json" }
    $auditPath = Join-Path $outputRoot $auditName
    if (-not (Test-Path -LiteralPath $auditPath -PathType Leaf)) {
        throw "Expected audit is missing: $auditPath"
    }
    $audit = Get-Content -Raw -LiteralPath $auditPath | ConvertFrom-Json
    if ($audit.within_budget -ne $true) {
        throw "Budget audit failed for $selection."
    }
    if ($audit.within_required_token_band -ne $true) {
        throw "Stage token-utilization audit failed for $selection."
    }
    if ([int64]$audit.minimum_stage_tokens -ne $minimumStageTokens) {
        throw "Unexpected minimum stage-token requirement for ${selection}: $($audit.minimum_stage_tokens)"
    }

    $expectedLedgers = if ($Phase -eq "phase1") {
        $phase1EngineCount
    } else {
        $phase1EngineCount + $continuationStageCount
    }
    if ([int]$audit.stage_ledgers -ne $expectedLedgers) {
        throw "Unexpected ledger count for ${selection}: $($audit.stage_ledgers)"
    }
    $stageUsage = @($audit.stage_token_usage)
    if ($stageUsage.Count -ne $expectedLedgers) {
        throw "Unexpected per-stage utilization count for ${selection}: $($stageUsage.Count)"
    }
    foreach ($stage in $stageUsage) {
        $stageTokens = [int64]$stage.used_or_conservatively_reserved_tokens
        if ($stageTokens -lt $minimumStageTokens -or $stageTokens -gt $stageTokenCap) {
            throw "Stage outside required token band: $($stage.path) used $stageTokens; expected $minimumStageTokens-$stageTokenCap"
        }
    }
    if ($Phase -eq "phase2") {
        $phase2Stages = @($stageUsage | Where-Object { [string]$_.path -like "stages/phase2/*" })
        if ($phase2Stages.Count -ne 1) {
            throw "Expected exactly one Phase-2 continuation ledger for ${selection}; found $($phase2Stages.Count)."
        }
        $finalPrompt = Join-Path $outputRoot "omni_4m_outputs\$selection\optimized_omni_prompt_$selection.txt"
        if (-not (Test-Path -LiteralPath $finalPrompt -PathType Leaf)) {
            throw "Final Omni prompt is missing: $finalPrompt"
        }
        if ((Get-Item -LiteralPath $finalPrompt).Length -le 1) {
            throw "Final Omni prompt is empty: $finalPrompt"
        }
    }
    $minimumExpectedTokens = [int64]$expectedLedgers * $minimumStageTokens
    $auditedTokens = [int64]$audit.used_or_conservatively_reserved_tokens
    if ($auditedTokens -lt $minimumExpectedTokens -or $auditedTokens -gt [int64]$audit.token_cap) {
        throw "Aggregate tokens outside the required range for ${selection}: $auditedTokens"
    }
    Write-Host "AUDIT_OK $selection tokens=$($audit.used_or_conservatively_reserved_tokens)/$($audit.token_cap) usd=$($audit.used_or_conservatively_reserved_usd)/$($audit.usd_cap)"
}

if (-not $RunAll -and $Selections.Count -gt 1) {
    Write-Host ""
    Write-Host "Safe default stopped after $($targets[0]). Inspect its prompts, reports, and audit."
    Write-Host "Pass -RunAll only when you want the remaining requested selections to proceed."
}
