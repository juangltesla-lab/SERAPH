# Instala solamente la voz de respaldo. Fish puede funcionar aunque falle esta descarga.
if ($env:SERAPH_PIPER_VOICE) { return }
$seraphDir = if ($env:SERAPH_HOME) { $env:SERAPH_HOME } else { Join-Path $env:LOCALAPPDATA 'Seraph-PC' }
$destDir = Join-Path $seraphDir 'models\piper'
$origin = 'https://huggingface.co/rhasspy/piper-voices/resolve/9642c3d66c983be64ac78d7c95eaa30aee17f638/es/es_MX/ald/medium'
$voiceFiles = @{
    'es_MX-ald-medium.onnx'      = '6CA4B9BC22B3FA19792C212822186FA0F34CB73C1BDCED6BE83E4038AA946E10'
    'es_MX-ald-medium.onnx.json' = '94BD0137C7736B2B13EC5C04943E4A0A121B2793AD4BF20C64D625365839EDC9'
}
try {
    [IO.Directory]::CreateDirectory($destDir) | Out-Null
    foreach ($name in $voiceFiles.Keys) {
        $dest = Join-Path $destDir $name
        if ((Test-Path -LiteralPath $dest) -and ((Get-FileHash -LiteralPath $dest).Hash -eq $voiceFiles[$name])) { continue }
        $part = Join-Path $destDir ([guid]::NewGuid().ToString() + '.part')
        try {
            & curl.exe -fsSL --retry 2 --connect-timeout 10 --max-time 120 -o $part "$origin/$name"
            if ($LASTEXITCODE -ne 0 -or (Get-FileHash -LiteralPath $part).Hash -ne $voiceFiles[$name]) {
                throw "No se pudo verificar $name"
            }
            Move-Item -LiteralPath $part -Destination $dest -Force -ErrorAction Stop
        } finally {
            if (Test-Path -LiteralPath $part) { Remove-Item -LiteralPath $part }
        }
    }
} catch { Write-Warning "La voz local Piper queda pendiente. $($_.Exception.Message)" }
