[CmdletBinding()]
param(
    [string]$WorkspaceRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$Phase1Base = "omni_4m_total_campaign",
    [string]$Destination = "omni-phase1-green-rouge-vote-a100-4m-total.zip"
)

$ErrorActionPreference = "Stop"
$workspace = (Resolve-Path -LiteralPath $WorkspaceRoot).Path
$phase1 = if ([IO.Path]::IsPathRooted($Phase1Base)) {
    (Resolve-Path -LiteralPath $Phase1Base).Path
} else {
    (Resolve-Path -LiteralPath (Join-Path $workspace $Phase1Base)).Path
}
$destinationPath = if ([IO.Path]::IsPathRooted($Destination)) {
    [IO.Path]::GetFullPath($Destination)
} else {
    [IO.Path]::GetFullPath((Join-Path $workspace $Destination))
}
$destinationParent = Split-Path -Parent $destinationPath
New-Item -ItemType Directory -Path $destinationParent -Force | Out-Null

$selections = @(
    "CTH_R1", "CTH_R2", "CTH_R3", "CTH_R4",
    "CXR_R1", "CXR_R2", "CXR_R3", "CXR_R4"
)
$temporaryBase = [IO.Path]::GetTempPath()
$temporary = Join-Path $temporaryBase ("omni-rerank-bundle-" + [guid]::NewGuid().ToString("N"))
$bundle = Join-Path $temporary "bundle"
New-Item -ItemType Directory -Path $bundle -Force | Out-Null

function Copy-BundleFile {
    param(
        [Parameter(Mandatory)][string]$Source,
        [Parameter(Mandatory)][string]$RelativeDestination
    )
    $sourcePath = (Resolve-Path -LiteralPath $Source).Path
    $target = Join-Path $bundle $RelativeDestination
    New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force | Out-Null
    Copy-Item -LiteralPath $sourcePath -Destination $target -Force
}

try {
    foreach ($relative in @(
        "pyproject.toml",
        "requirements-omni-colab.txt",
        "Omni_Phase1_GREEN_ROUGE_Rerank_A100.ipynb",
        "OMNI_PHASE1_GREEN_ROUGE_RERANK.md",
        "scripts\rerank_phase1_composite.py",
        "configs\omni_radiology_deepseek_v4pro_gmicloud_4m_total.json"
    )) {
        Copy-BundleFile -Source (Join-Path $workspace $relative) -RelativeDestination $relative
    }

    $packageRoot = Join-Path $workspace "radiology_omni"
    foreach ($file in Get-ChildItem -LiteralPath $packageRoot -Recurse -Filter "*.py" -File) {
        $relative = [IO.Path]::GetRelativePath($workspace, $file.FullName)
        Copy-BundleFile -Source $file.FullName -RelativeDestination $relative
    }

    $datasetRoot = Join-Path $workspace "dataset_jsonl"
    $trainingFiles = @(Get-ChildItem -LiteralPath $datasetRoot -Recurse -Filter "*_train.jsonl" -File)
    if ($trainingFiles.Count -ne 8) {
        throw "Expected exactly eight training JSONLs; found $($trainingFiles.Count)."
    }
    foreach ($file in $trainingFiles) {
        $relative = [IO.Path]::GetRelativePath($workspace, $file.FullName)
        Copy-BundleFile -Source $file.FullName -RelativeDestination $relative
    }

    foreach ($selection in $selections) {
        $selectionRoot = Join-Path $phase1 $selection
        foreach ($relative in @(
            "run_manifest.json",
            "phase1_budget_audit.json",
            "phase1_summary.json",
            ("phase1_audits\{0}.json" -f $selection),
            ("phase1_candidates\{0}\candidate_registry.json" -f $selection),
            ("phase1_candidates\{0}\optimized_gepa_prompt_{0}.txt" -f $selection),
            ("phase1_candidates\{0}\optimized_autoresearch_prompt_{0}.txt" -f $selection),
            ("phase1_candidates\{0}\optimized_meta_harness_prompt_{0}.txt" -f $selection)
        )) {
            Copy-BundleFile `
                -Source (Join-Path $selectionRoot $relative) `
                -RelativeDestination (Join-Path ("phase1_campaign\" + $selection) $relative)
        }
    }

    $manifestEntries = @(
        Get-ChildItem -LiteralPath $bundle -Recurse -File |
            Sort-Object FullName |
            ForEach-Object {
                [ordered]@{
                    path = [IO.Path]::GetRelativePath($bundle, $_.FullName).Replace("\", "/")
                    bytes = $_.Length
                    sha256 = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
                }
            }
    )
    $manifest = [ordered]@{
        schema_version = 1
        purpose = "Omni Phase-1 fresh matched GREEN/ROUGE optimize_vote"
        secret_files_included = $false
        selections = $selections
        file_count_before_manifest = $manifestEntries.Count
        files = $manifestEntries
    }
    $manifestJson = $manifest | ConvertTo-Json -Depth 8
    [IO.File]::WriteAllText(
        (Join-Path $bundle "bundle_manifest.json"),
        $manifestJson + [Environment]::NewLine,
        [Text.UTF8Encoding]::new($false)
    )

    if (Test-Path -LiteralPath $destinationPath) {
        Remove-Item -LiteralPath $destinationPath -Force
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $createdArchive = [IO.Compression.ZipFile]::Open(
        $destinationPath,
        [IO.Compression.ZipArchiveMode]::Create
    )
    try {
        foreach ($file in Get-ChildItem -LiteralPath $bundle -Recurse -File | Sort-Object FullName) {
            $entryName = [IO.Path]::GetRelativePath($bundle, $file.FullName).Replace("\", "/")
            [IO.Compression.ZipFileExtensions]::CreateEntryFromFile(
                $createdArchive,
                $file.FullName,
                $entryName,
                [IO.Compression.CompressionLevel]::Optimal
            ) | Out-Null
        }
    } finally {
        $createdArchive.Dispose()
    }

    $archive = [IO.Compression.ZipFile]::OpenRead($destinationPath)
    try {
        $entryNames = @($archive.Entries | ForEach-Object FullName)
        foreach ($required in @(
            "bundle_manifest.json",
            "scripts/rerank_phase1_composite.py",
            "Omni_Phase1_GREEN_ROUGE_Rerank_A100.ipynb"
        )) {
            if ($required -notin $entryNames) {
                throw "Built archive is missing required entry: $required"
            }
        }
    } finally {
        $archive.Dispose()
    }

    $zipItem = Get-Item -LiteralPath $destinationPath
    $zipHash = (Get-FileHash -LiteralPath $destinationPath -Algorithm SHA256).Hash.ToLowerInvariant()
    Write-Host "BUNDLE_READY $destinationPath"
    Write-Host "BYTES $($zipItem.Length)"
    Write-Host "SHA256 $zipHash"
} finally {
    $resolvedTemporary = [IO.Path]::GetFullPath($temporary)
    $resolvedTempBase = [IO.Path]::GetFullPath($temporaryBase)
    if (
        $resolvedTemporary.StartsWith($resolvedTempBase, [StringComparison]::OrdinalIgnoreCase) -and
        (Split-Path -Leaf $resolvedTemporary).StartsWith("omni-rerank-bundle-", [StringComparison]::Ordinal)
    ) {
        Remove-Item -LiteralPath $resolvedTemporary -Recurse -Force -ErrorAction SilentlyContinue
    }
}
