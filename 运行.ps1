param(
    [ValidateSet('复算','现场标定','现场采集')]
    [string]$模式='复算',
    [int]$列=9,
    [int]$行=6,
    [double]$格长毫米=0,
    [string]$标定文件,
    [int]$帧数=5,
    [int]$测量格数=9,
    [double]$参考跨度毫米=216
)
$deps=Join-Path $PSScriptRoot '../../.labwork/lib'
$runtime=Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
$localRuntime=Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (Test-Path -LiteralPath $localRuntime -PathType Leaf) {
    $runtime=$localRuntime
} elseif ((Test-Path $deps) -and (Test-Path $runtime)) {
    $env:PYTHONPATH=(Resolve-Path $deps).Path + ";" + (Join-Path $PSScriptRoot "../../.labwork/igevlib")
} else {
    $runtime='python'
}
switch ($模式) {
    '复算' {
        $照片=Join-Path $PSScriptRoot '固定九格_20261201_192226'
        $参数=Join-Path $PSScriptRoot '重新对焦_20261201_125315/参数/标定.npz'
        $程序=Join-Path $PSScriptRoot '固定九格测量.py'
        & $runtime -X utf8 $程序 $照片 $参数 --sgbm
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $runtime -X utf8 $程序 $照片 $参数 --igev
    }
    '现场标定' {
        if ($格长毫米 -le 0) { throw '请传入尺量的格长毫米' }
        & $runtime -X utf8 (Join-Path $PSScriptRoot '现场标定.py') --cols $列 --rows $行 --pitch $格长毫米
    }
    '现场采集' {
        if (-not (Test-Path -LiteralPath "$标定文件" -PathType Leaf)) { throw '请提供本机标定文件的路径' }
        & $runtime -X utf8 (Join-Path $PSScriptRoot '重建测量.py') --camera 1 --frames $帧数 --calibration $标定文件 --board $列 $行 --span $测量格数 --reference-mm $参考跨度毫米 --igev
    }
}
exit $LASTEXITCODE
