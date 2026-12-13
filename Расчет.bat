@echo off
call "%~dp0run.bat" experiments.py
set "result=%errorlevel%"
pause
exit /b %result%
