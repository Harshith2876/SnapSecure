@echo off
setlocal
cd /d "%~dp0.."

echo ==============================================
echo        SnapSecure Windows Installation
echo ==============================================
echo.

where py >nul 2>&1
if %errorlevel%==0 (
    set "PYTHON_COMMAND=py -3"
) else (
    where python >nul 2>&1
    if errorlevel 1 goto python_missing
    set "PYTHON_COMMAND=python"
)

echo Python was found. Creating the local environment...
%PYTHON_COMMAND% -m venv .venv
if errorlevel 1 goto venv_failed

call ".venv\Scripts\activate.bat"
if errorlevel 1 goto activate_failed

echo.
echo Upgrading pip...
python -m pip install --upgrade pip
if errorlevel 1 goto install_failed

echo.
echo Installing SnapSecure dependencies (RapidOCR ONNX engine, OpenCV, PyWin32)...
python -m pip install -r requirements.txt
if errorlevel 1 goto install_failed

echo.
echo SnapSecure Python packages and RapidOCR ONNX weights ready.

:install_success
echo.
echo Installation finished successfully.
echo Double-click scripts\run_windows.bat to start SnapSecure.
pause
exit /b 0

:python_missing
echo ERROR: Python was not found.
echo Install Python 3.10, 3.11, 3.12, 3.13, or 3.14 and select "Add Python to PATH".
pause
exit /b 1

:venv_failed
echo ERROR: The .venv environment could not be created.
echo Check Python and available disk space, then try again.
pause
exit /b 1

:activate_failed
echo ERROR: The .venv environment could not be activated.
echo Delete the incomplete .venv folder and run this installer again.
pause
exit /b 1

:install_failed
echo ERROR: A package could not be installed.
echo Check the internet connection and see README.md for help.
pause
exit /b 1
