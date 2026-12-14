$ErrorActionPreference = 'Stop'
# Scope environment changes to this entry point, including when invoked from an IDE.
$names = 'PATH','PYTHONPATH','PYTHONUTF8','PYTHONNOUSERSITE','PYTHONDONTWRITEBYTECODE','GDAL_PAM_ENABLED','NO_ALBUMENTATIONS_UPDATE','TEMP','TMP','PYTHONHOME','PROJ_LIB','PROJ_DATA','GDAL_DATA'
$saved = @{}
foreach ($name in $names) { $saved[$name] = [Environment]::GetEnvironmentVariable($name,'Process') }
try {
    $runtime = Join-Path (Split-Path -Parent $PSScriptRoot) '运行环境'
    $controller = Join-Path $runtime 'python\cpython-3.13.14-windows-x86_64-none\python.exe'
    $compute = Join-Path $runtime 'rsbuilding-win'
    $env:PATH = "$compute;$compute\Library\bin;$env:PATH"
    $env:PYTHONPATH = Join-Path $PSScriptRoot 'src'
    $env:PYTHONHOME = $null
    $env:PROJ_LIB = $null
    $env:PROJ_DATA = $null
    $env:GDAL_DATA = $null
    $env:PYTHONUTF8 = '1'
    $env:PYTHONNOUSERSITE = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:NO_ALBUMENTATIONS_UPDATE = '1'
    $env:GDAL_PAM_ENABLED = 'NO'
    $env:TMP = Join-Path $runtime 'tmp'
    $env:TEMP = $env:TMP
    [void][IO.Directory]::CreateDirectory($env:TMP)
    if ($args.Count -eq 0) { $args = @('status') }
    switch ($args[0]) {
        'verify' { & $controller -s "$PSScriptRoot\tools\verify_f_package.py" }
        'bind' {
            if ($args.Count -ne 3) { throw 'Use bind NEW_BATCH.json NEW_MANIFEST.json' }
            & $controller -s "$PSScriptRoot\tools\verify_f_package.py" --bind $args[1] $args[2]
        }
        default { & $controller -s "$PSScriptRoot\run.py" system @args }
    }
    $result = $LASTEXITCODE
} finally {
    foreach ($name in $names) { [Environment]::SetEnvironmentVariable($name,$saved[$name],'Process') }
}
exit $result
