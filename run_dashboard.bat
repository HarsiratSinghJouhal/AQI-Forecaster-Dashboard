@echo off
echo ===================================================
echo Setting up the AQI Dashboard Environment...
echo ===================================================

:: Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: Python is not installed or not in your PATH.
    pause
    exit /b
)

:: Install requirements
echo Installing necessary libraries (this may take a minute)...
pip install -r requirements.txt

:: Run the app
echo.
echo Launching Dashboard...
streamlit run app.py

pause