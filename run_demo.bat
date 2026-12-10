@echo off
rem rocketrt web demo for native Windows: uses the "python" on PATH (or set PYTHON=C:\path\to\python.exe first).
cd /d "%~dp0"
if "%PYTHON%"=="" set PYTHON=python
echo Starting the rocketrt demo (first start loads the models, ~10-20 s) ...
start "rocketrt server (close this window to stop)" %PYTHON% -m rocketrt.app
set /a n=0
:wait
timeout /t 1 /nobreak >nul
set /a n+=1
curl.exe -s http://localhost:7860/api/info >nul 2>&1 && goto open
if %n% lss 120 goto wait
echo The server did not answer within 120 s. Check the "rocketrt server" window for errors.
pause
exit /b 1
:open
start "" http://localhost:7860
