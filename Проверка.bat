@echo off
call "%~dp0run.bat" -m unittest -v
set "result=%errorlevel%"
pause
exit /b %result%
