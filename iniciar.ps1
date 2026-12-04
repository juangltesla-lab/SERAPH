param([switch]$SoloInstalar, [switch]$Verificar)
$ErrorActionPreference = 'Stop'
$env:PSModulePath = (Join-Path $PSHOME 'Modules') + [IO.Path]::PathSeparator + $env:PSModulePath
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath '.env')) {
    Copy-Item -LiteralPath '.env.example' -Destination '.env'
    Write-Host 'Se ha creado .env. Completa GEMINI_API_KEY y FISH_API_KEY para activar ambos proveedores.'
}
# Compartido entre arranques; no se requiere activar un entorno ni ser administrador.
$runtime = if ($env:SERAPH_RUNTIME) { $env:SERAPH_RUNTIME } else { Join-Path $env:LOCALAPPDATA 'Seraph-PC\runtime-v1' }
$venv = Join-Path $runtime 'python'
$python = Join-Path $venv 'Scripts\python.exe'
$js = Join-Path $runtime 'js'
New-Item -ItemType Directory -Force $runtime,$js | Out-Null
if (-not (Test-Path -LiteralPath $python)) {
    $bundled = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
    $candidates = @()
    if (Get-Command py.exe -ErrorAction SilentlyContinue) {
        $fromLauncher = & py.exe -3.12 -c 'import sys;print(sys.executable)' 2>$null
        if ($LASTEXITCODE -eq 0) { $candidates += $fromLauncher }
    }
    $candidates += $bundled
    $pathPython = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($pathPython -and $pathPython.Source -notmatch 'WindowsApps') { $candidates += $pathPython.Source }
    foreach ($candidate in $candidates) {
        if (-not (Test-Path -LiteralPath $candidate)) { continue }
        & $candidate -c 'import sys;sys.exit(0 if sys.version_info[:2] == (3,12) and sys.maxsize > 2**32 else 1)'
        if ($LASTEXITCODE -eq 0) {
            & $candidate -m venv $venv
            if ($LASTEXITCODE -ne 0) { throw 'Fallo al crear el entorno Python.' }
            break
        }
    }
    if (-not (Test-Path $python)) { throw 'Se necesita Python 3.12 x64. Instalar desde python.org y volver a abrir.' }
}
if (-not (Get-Command node.exe -ErrorAction SilentlyContinue) -or -not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) { throw 'Se necesita Node.js con npm en el PATH.' }
& node.exe -e 'const [major,minor]=process.versions.node.split(String.fromCharCode(46)).map(Number);process.exit(major>22 || (major===22 && minor>=12) ? 0 : 1)'
if ($LASTEXITCODE -ne 0) { throw 'Se necesita Node.js 22.12 o posterior.' }
$requirements = ((Get-FileHash -LiteralPath requirements.txt,requirements-pc.lock).Hash -join '/')
$stamp = Join-Path $runtime 'requirements.sha256'
if (-not (Test-Path $stamp) -or (Get-Content $stamp -Raw).Trim() -ne $requirements) {
    & $python -m pip install --disable-pip-version-check -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Fallo al instalar dependencias Python.' }
    Set-Content -LiteralPath $stamp -Value $requirements
}
$lock = (Get-FileHash -LiteralPath package-lock.json).Hash
$stamp = Join-Path $js 'lock.sha256'
if (-not (Test-Path $stamp) -or (Get-Content $stamp -Raw).Trim() -ne $lock -or -not (Test-Path (Join-Path $js 'node_modules'))) {
    Copy-Item -LiteralPath package.json,package-lock.json -Destination $js
    & npm.cmd ci --prefix $js --ignore-scripts --no-audit --no-fund
    if ($LASTEXITCODE -ne 0) { throw 'Fallo al instalar el lector matematico.' }
    Set-Content -LiteralPath $stamp -Value $lock
}
$env:NODE_PATH = Join-Path $js 'node_modules'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
& (Join-Path $PSScriptRoot 'scripts\preparar_voz_portatil.ps1')
if ($Verificar) {
    & $python -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    # La prueba de voz local genera muestras SAPI en un proceso independiente.
    $env:SERAPH_TTS_PROVIDER = 'windows'
    & $python -m tests.live
    exit $LASTEXITCODE
}
if (-not $SoloInstalar) {
    # Si hay una instancia anterior de SERAPH ocupando el puerto 8765, cerrarla limpiamente para cargar los cambios recientes
    $targetPort = if ($env:SERAPH_PORT) { [int]$env:SERAPH_PORT } else { 8765 }
    $listeners = Get-NetTCPConnection -LocalPort $targetPort -State Listen -ErrorAction SilentlyContinue
    foreach ($conn in $listeners) {
        $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$($conn.OwningProcess)" -ErrorAction SilentlyContinue
        if ($proc -and ($proc.CommandLine -match 'app\.launch|app\.main:app')) {
            Write-Host "Cerrando instancia previa de SERAPH en puerto $targetPort (PID $($proc.ProcessId))..."
            Stop-Process -Id $proc.ProcessId -Force -ErrorAction SilentlyContinue
            Start-Sleep -Milliseconds 600
        }
    }
    & $python -m app.launch
    exit $LASTEXITCODE
}

