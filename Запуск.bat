@echo off
call "%~dp0run.bat" demo.py
set "result=%errorlevel%"
if not "%result%"=="0" pause
exit /b %result%
