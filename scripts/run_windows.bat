@echo off
setlocal
cd /d "%~dp0.."

if not exist ".venv\Scripts\activate.bat" goto not_installed
call ".venv\Scripts\activate.bat"
if errorlevel 1 goto activate_failed

echo ==============================================
echo              SnapSecure is starting
echo ==============================================
echo.
echo Local URL: http://127.0.0.1:5000
echo Press CTRL + C to stop the server.
echo Keep this window open while using SnapSecure.
echo.

start "" "http://127.0.0.1:5000"
python app.py

echo.
echo SnapSecure has stopped.
pause
exit /b 0

:not_installed
echo ERROR: SnapSecure is not installed yet.
echo Double-click scripts\install_windows.bat first.
pause
exit /b 1

:activate_failed
echo ERROR: The .venv environment could not be activated.
echo Run scripts\install_windows.bat again.
pause
exit /b 1
