# 使用已安装的 Python 3.13 和 PyInstaller 生成原生单文件桌面程序。
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $pythonExe = (Get-Command python -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Source
    $version = if ($pythonExe) { & $pythonExe -B -c "import sys; print('%d.%d' % sys.version_info[:2])" }
    if ($version -ne '3.13') {
        $pythonExe = & py -3.13 -B -c "import sys; print(sys.executable)"
        if ($LASTEXITCODE -ne 0 -or -not $pythonExe) { throw '找不到 Python 3.13。' }
    }
    & $pythonExe -B build_icon.py
    if ($LASTEXITCODE -ne 0) { throw '图标生成失败。' }
    # 资源使用绝对路径，以便位于 .build 中的构建规格也能定位项目资源。
    $iconFile = (Resolve-Path -LiteralPath 'assets\app_icon.ico').Path
    $badgeFile = (Resolve-Path -LiteralPath 'assets\app_badge.png').Path
    $buildDir = Join-Path $PSScriptRoot 'finetune\.cache\app-build'
    New-Item -ItemType Directory -Path $buildDir -Force | Out-Null
    $priorConfig = $env:PYINSTALLER_CONFIG_DIR
    try {
        $env:PYINSTALLER_CONFIG_DIR = Join-Path $buildDir 'config'
        & $pythonExe -B -m PyInstaller --noconfirm --clean --onefile --windowed --name 'GPT龙语翻译器' --icon $iconFile --add-data "$iconFile;assets" --add-data "$badgeFile;assets" --distpath '.' --workpath (Join-Path $buildDir 'work') --specpath $buildDir main.py
        if ($LASTEXITCODE -ne 0) { throw 'PyInstaller 打包失败。' }
    }
    finally {
        $env:PYINSTALLER_CONFIG_DIR = $priorConfig
    }
    $bundle = Get-Item -LiteralPath '.\GPT龙语翻译器.exe' -ErrorAction Stop
    Write-Host ('已生成 {0}（{1:N2} MiB，{2:N0} 字节）' -f $bundle.FullName, ($bundle.Length / 1MB), $bundle.Length)
}
finally {
    Pop-Location
}
