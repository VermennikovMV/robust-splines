@echo off
setlocal
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
if exist "%ProgramData%\anaconda3\python.exe" (
  "%ProgramData%\anaconda3\python.exe" %*
) else (
  where py >nul 2>nul
  if errorlevel 1 (python %*) else (py -3 %*)
)
exit /b %errorlevel%
