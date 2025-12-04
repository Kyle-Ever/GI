@echo off
cd /d "%~dp0"
echo ========================================
echo Setup - Consumer Behavior Analysis System
echo ========================================
echo.

echo [1/3] Checking Python version...
python --version
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Python not found. Please install Python 3.9+
    pause
    exit /b 1
)
echo.

echo [2/3] Installing dependencies...
echo This may take a few minutes...
echo.
pip install -r requirements.txt
if %ERRORLEVEL% NEQ 0 (
    echo ERROR: Package installation failed
    pause
    exit /b 1
)
echo.

echo [3/3] Creating directories...
if not exist "storage\input" mkdir "storage\input"
if not exist "storage\output" mkdir "storage\output"
if not exist "storage\csv" mkdir "storage\csv"
echo OK
echo.

echo ========================================
echo Setup completed!
echo ========================================
echo.
echo Next step: Double-click start_app.bat
echo.
pause
