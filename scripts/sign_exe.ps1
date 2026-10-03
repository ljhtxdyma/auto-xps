# AutoXPS exe 代码签名（拿到证书后一键使用）
#
# 推荐用法 A（证书已装入本机证书库，按指纹，不传密码参数）：
#   powershell -File scripts\sign_exe.ps1 -Thumbprint ABCDEF0123...
# 用法 B（PFX 文件 + 密码）：
#   & .\scripts\sign_exe.ps1 -Pfx D:\certs\my.pfx -Password (Read-Host -AsSecureString)
# PFX 密码仍经 signtool /p 的进程参数传递，可能被有权限的进程检查工具看到。
# finally 清零 BSTR 不能保证清除不可变托管字符串或进程参数副本。
#
# 签名后请重新生成交付 zip（finalize_dist.py 只管拷贝，不签名）：
#   dist\AutoXPS 里 exe 已就地更新，重新 7z 打包即可
param(
    [Parameter(Mandatory = $true, ParameterSetName = "Pfx")] [string]$Pfx,
    [Parameter(ParameterSetName = "Pfx")] [securestring]$Password,
    [Parameter(Mandatory = $true, ParameterSetName = "Thumb")] [string]$Thumbprint,
    [string]$TimestampServer = "http://timestamp.digicert.com"
)

$ErrorActionPreference = "Stop"
$exe = Join-Path $PSScriptRoot "..\dist\AutoXPS\AutoXPS.exe"
if (-not (Test-Path $exe)) { throw "未找到 $exe，请先构建" }

$signtool = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin\*\x64\signtool.exe" -ErrorAction SilentlyContinue |
    Sort-Object FullName -Descending | Select-Object -First 1 -ExpandProperty FullName
if (-not $signtool) { $signtool = "C:\Program Files (x86)\Windows Kits\10\App Certification Kit\signtool.exe" }
if (-not (Test-Path $signtool)) { throw "未找到 signtool.exe（需 Windows SDK）" }

$common = @("sign", "/fd", "SHA256", "/tr", $TimestampServer, "/td", "SHA256")
if ($PSCmdlet.ParameterSetName -eq "Pfx") {
    $passwordBstr = [IntPtr]::Zero
    $pwdPlain = $null
    $pfxArguments = @("/f", $Pfx)
    try {
        if ($null -ne $Password -and $Password.Length -gt 0) {
            $passwordBstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($Password)
            $pwdPlain = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($passwordBstr)
            $pfxArguments += @("/p", $pwdPlain)
        }
        & $signtool @common @pfxArguments $exe
        if ($LASTEXITCODE -ne 0) { throw "签名失败 rc=$LASTEXITCODE" }
    } finally {
        if ($passwordBstr -ne [IntPtr]::Zero) {
            [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($passwordBstr)
            $passwordBstr = [IntPtr]::Zero
        }
        $pwdPlain = $null
        $pfxArguments = $null
    }
} else {
    & $signtool @common /sha1 $Thumbprint $exe
    if ($LASTEXITCODE -ne 0) { throw "签名失败 rc=$LASTEXITCODE" }
}

& $signtool verify /pa /v $exe
if ($LASTEXITCODE -ne 0) { throw "签名校验失败" }
Write-Host "已签名并验证：$exe（请重新打交付 zip）"
