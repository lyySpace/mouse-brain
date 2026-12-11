# Convert mousebrain atlas-space TIFFs to Imaris .ims on the Windows machine.
# The Linux server writes them to the shared network drive; nothing needs uploading.
#
# Usage (PowerShell):
#   .\scripts\imaris_convert.ps1 -VisDir "\\server\share\<output_root>\<subject>\vis" `
#                                -ImarisConvert "C:\Program Files\Bitplane\ImarisConvert x64 10.x\ImarisConvert.exe"
#
# Check the flags of your ImarisConvert version first:  & $ImarisConvert --help
param(
    [Parameter(Mandatory = $true)][string]$VisDir,
    [Parameter(Mandatory = $true)][string]$ImarisConvert,
    [string]$OutDir = $VisDir,
    [switch]$Force
)
$ErrorActionPreference = "Stop"
if (-not (Test-Path $ImarisConvert)) { throw "ImarisConvert not found: $ImarisConvert" }
$files = Get-ChildItem -Path $VisDir -Filter "*_space-atlas*.tif" | Sort-Object Name
if ($files.Count -eq 0) { throw "No *_space-atlas*.tif in $VisDir. Did 'mousebrain visualize' finish?" }
foreach ($f in $files) {
    $out = Join-Path $OutDir ($f.BaseName + ".ims")
    if ((Test-Path $out) -and -not $Force) { Write-Host "skip (exists) $out"; continue }
    Write-Host "convert $($f.Name) -> $out"
    & $ImarisConvert -i $f.FullName -o $out
    if ($LASTEXITCODE -ne 0) { throw "ImarisConvert failed on $($f.Name)" }
}
Write-Host "Done. In Imaris: open the raw layer, then Edit > Add Channels for the other .ims files."
