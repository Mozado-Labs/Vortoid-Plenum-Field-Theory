param(
    [string]$TexFile = ""
)

$ErrorActionPreference = "Stop"
$tectonicDir = Join-Path $env:LOCALAPPDATA "tectonic"
$tectonicExe = Join-Path $tectonicDir "tectonic.exe"

if (-not (Test-Path $tectonicExe)) {
    New-Item -ItemType Directory -Force -Path $tectonicDir | Out-Null
    $zipPath = Join-Path $tectonicDir "tectonic.zip"
    $url = "https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.17.0/tectonic-0.17.0-x86_64-pc-windows-msvc.zip"
    Write-Host "Downloading Tectonic to $tectonicDir..."
    Invoke-WebRequest -Uri $url -OutFile $zipPath -UseBasicParsing
    Expand-Archive -Path $zipPath -DestinationPath $tectonicDir -Force
    Remove-Item $zipPath -Force
}

$projectRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $projectRoot

# Export Proof Dependency DAG views and enforce all v1.0 + v1.1 gates before compiling PDFs
$venvPython = Join-Path $env:LOCALAPPDATA "pft5_venv\Scripts\python.exe"
$pythonExe = if (Test-Path $venvPython) { $venvPython } else { "python" }
$exporterScript = Join-Path $PSScriptRoot "export_proof_views.py"
if (Test-Path $exporterScript) {
    Write-Host "Running Proof DAG audit & view export..."
    & $pythonExe $exporterScript --all
    if ($LASTEXITCODE -ne 0) {
        throw "Proof DAG audit / view export failed with exit code $LASTEXITCODE"
    }
}

$mainTex = (Resolve-Path (Join-Path $PSScriptRoot "..\theory\main.tex")).Path
$expTexPath = Join-Path $PSScriptRoot "..\theory\exploratory_horizons.tex"
$expTex = if (Test-Path $expTexPath) { (Resolve-Path $expTexPath).Path } else { $null }
$trkTexPath = Join-Path $PSScriptRoot "..\theory\bottom_up_proof_tracker.tex"
$trkTex = if (Test-Path $trkTexPath) { (Resolve-Path $trkTexPath).Path } else { $null }
$suppTexPath = Join-Path $PSScriptRoot "..\theory\computational_verification_supplement.tex"
$suppTex = if (Test-Path $suppTexPath) { (Resolve-Path $suppTexPath).Path } else { $null }
$plainTexPath = Join-Path $PSScriptRoot "..\theory\plain_language_guide.tex"
$plainTex = if (Test-Path $plainTexPath) { (Resolve-Path $plainTexPath).Path } else { $null }

function Build-SingleTex {
    param([string]$PathToTex)
    $resolved = (Resolve-Path $PathToTex).Path
    $builtPdf = [System.IO.Path]::ChangeExtension($resolved, ".pdf")
    & $tectonicExe $resolved
    if ($LASTEXITCODE -ne 0) {
        throw "Tectonic failed on $resolved with exit code $LASTEXITCODE"
    }
    Write-Host "PDF built: $builtPdf"

    if ([string]::Equals($resolved, $mainTex, [System.StringComparison]::OrdinalIgnoreCase)) {
        $projectPdf = Join-Path $projectRoot "main.pdf"
        $projectNamedPdf = Join-Path $projectRoot "Vortoid_Plenum_Field_Theory.pdf"
        $workspaceNamedPdf = Join-Path $workspaceRoot "Vortoid_Plenum_Field_Theory.pdf"
        Copy-Item -Path $builtPdf -Destination $projectPdf -Force
        Copy-Item -Path $builtPdf -Destination $projectNamedPdf -Force
        Copy-Item -Path $builtPdf -Destination $workspaceNamedPdf -Force
        Write-Host "PDF copied to PFT_5.0 root: $projectPdf"
        Write-Host "PDF copied to PFT_5.0 root: $projectNamedPdf"
        Write-Host "PDF copied to workspace root: $workspaceNamedPdf"
    } elseif ($expTex -and [string]::Equals($resolved, $expTex, [System.StringComparison]::OrdinalIgnoreCase)) {
        $expProjectPdf = Join-Path $projectRoot "exploratory_horizons.pdf"
        $expNamedPdf = Join-Path $projectRoot "VPFT_Exploratory_Horizons_Working_Paper.pdf"
        $expWorkspacePdf = Join-Path $workspaceRoot "VPFT_Exploratory_Horizons_Working_Paper.pdf"
        Copy-Item -Path $builtPdf -Destination $expProjectPdf -Force
        Copy-Item -Path $builtPdf -Destination $expNamedPdf -Force
        Copy-Item -Path $builtPdf -Destination $expWorkspacePdf -Force
        Write-Host "PDF copied to PFT_5.0 root: $expProjectPdf"
        Write-Host "PDF copied to PFT_5.0 root: $expNamedPdf"
        Write-Host "PDF copied to workspace root: $expWorkspacePdf"
    } elseif ($trkTex -and [string]::Equals($resolved, $trkTex, [System.StringComparison]::OrdinalIgnoreCase)) {
        $trkProjectPdf = Join-Path $projectRoot "bottom_up_proof_tracker.pdf"
        $trkNamedPdf = Join-Path $projectRoot "VPFT_Bottom_Up_Proof_Tracker_Working_Paper.pdf"
        $trkWorkspacePdf = Join-Path $workspaceRoot "VPFT_Bottom_Up_Proof_Tracker_Working_Paper.pdf"
        Copy-Item -Path $builtPdf -Destination $trkProjectPdf -Force
        Copy-Item -Path $builtPdf -Destination $trkNamedPdf -Force
        Copy-Item -Path $builtPdf -Destination $trkWorkspacePdf -Force
        Write-Host "PDF copied to PFT_5.0 root: $trkProjectPdf"
        Write-Host "PDF copied to PFT_5.0 root: $trkNamedPdf"
        Write-Host "PDF copied to workspace root: $trkWorkspacePdf"
    } elseif ($suppTex -and [string]::Equals($resolved, $suppTex, [System.StringComparison]::OrdinalIgnoreCase)) {
        $suppProjectPdf = Join-Path $projectRoot "computational_verification_supplement.pdf"
        $suppNamedPdf = Join-Path $projectRoot "VPFT_Computational_Verification_Supplement.pdf"
        $suppWorkspacePdf = Join-Path $workspaceRoot "VPFT_Computational_Verification_Supplement.pdf"
        Copy-Item -Path $builtPdf -Destination $suppProjectPdf -Force
        Copy-Item -Path $builtPdf -Destination $suppNamedPdf -Force
        Copy-Item -Path $builtPdf -Destination $suppWorkspacePdf -Force
        Write-Host "PDF copied to PFT_5.0 root: $suppProjectPdf"
        Write-Host "PDF copied to PFT_5.0 root: $suppNamedPdf"
        Write-Host "PDF copied to workspace root: $suppWorkspacePdf"
    } elseif ($plainTex -and [string]::Equals($resolved, $plainTex, [System.StringComparison]::OrdinalIgnoreCase)) {
        $plainProjectPdf = Join-Path $projectRoot "plain_language_guide.pdf"
        $plainNamedPdf = Join-Path $projectRoot "VPFT_Plain_Language_Guide.pdf"
        $plainWorkspacePdf = Join-Path $workspaceRoot "VPFT_Plain_Language_Guide.pdf"
        Copy-Item -Path $builtPdf -Destination $plainProjectPdf -Force
        Copy-Item -Path $builtPdf -Destination $plainNamedPdf -Force
        Copy-Item -Path $builtPdf -Destination $plainWorkspacePdf -Force
        Write-Host "PDF copied to PFT_5.0 root: $plainProjectPdf"
        Write-Host "PDF copied to PFT_5.0 root: $plainNamedPdf"
        Write-Host "PDF copied to workspace root: $plainWorkspacePdf"
    }
}

if ([string]::IsNullOrWhiteSpace($TexFile)) {
    Build-SingleTex -PathToTex $mainTex
    if ($expTex) {
        Build-SingleTex -PathToTex $expTex
    }
    if ($trkTex) {
        Build-SingleTex -PathToTex $trkTex
    }
    if ($suppTex) {
        Build-SingleTex -PathToTex $suppTex
    }
    if ($plainTex) {
        Build-SingleTex -PathToTex $plainTex
    }
} else {
    Build-SingleTex -PathToTex $TexFile
}
