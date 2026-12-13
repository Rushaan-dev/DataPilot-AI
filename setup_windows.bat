@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo Chat with Your CSV - Windows Setup
echo ==========================================

python --version
if errorlevel 1 (
    echo Python was not found. Install Python 3.14 and enable PATH.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo Could not create virtual environment.
        pause
        exit /b 1
    )
)

echo Upgrading pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 (
    echo pip upgrade failed. Check your internet connection.
    pause
    exit /b 1
)

echo Installing project dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Dependency installation failed. Read the error above.
    pause
    exit /b 1
)

echo Running installation and project checks...
".venv\Scripts\python.exe" check_environment.py
if errorlevel 1 (
    echo Preflight checks failed. Review the errors above.
    pause
    exit /b 1
)

if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo Created .env. Add your Gemini API key there, or enter it in the app sidebar.
)

echo.
echo Setup complete. Run run_windows.bat to start the app.
pause
