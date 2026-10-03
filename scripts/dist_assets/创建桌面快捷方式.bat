@echo off
setlocal
chcp 65001 >nul
rem AutoXPS.exe / app.ico / Desktop are resolved without interpolating paths into PowerShell code.
set "AUTOXPS_SHORTCUT_ROOT=%~dp0"
powershell -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $dir=$env:AUTOXPS_SHORTCUT_ROOT; $exe=Join-Path $dir 'AutoXPS.exe'; $ico=Join-Path $dir 'app.ico'; if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw 'AutoXPS.exe missing' }; if (-not (Test-Path -LiteralPath $ico -PathType Leaf)) { throw 'app.ico missing' }; $desktop=[Environment]::GetFolderPath('Desktop'); $ws=New-Object -ComObject WScript.Shell; $lnk=$ws.CreateShortcut((Join-Path $desktop 'AutoXPS.lnk')); $lnk.TargetPath=$exe; $lnk.WorkingDirectory=$dir; $lnk.IconLocation=$ico; $lnk.Description='AutoXPS - XPS analysis workspace'; $lnk.Save(); Write-Host 'AutoXPS desktop shortcut created.'"
set "AUTOXPS_SHORTCUT_EXIT=%ERRORLEVEL%"
if not "%AUTOXPS_SHORTCUT_EXIT%"=="0" echo 创建失败，请查看上方错误信息。
pause
exit /b %AUTOXPS_SHORTCUT_EXIT%
