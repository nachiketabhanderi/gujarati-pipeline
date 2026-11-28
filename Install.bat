@echo off
rem One-time setup for the Gujarati Script Pipeline.
cd /d "%~dp0"
echo Installing Python packages (this can take a few minutes)...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Package install FAILED. Is Python installed and "Add Python to PATH" ticked?
    pause
    exit /b 1
)
echo.
where ffmpeg >nul 2>nul || echo WARNING: ffmpeg not found. Run:  winget install Gyan.FFmpeg
if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo Created .env - open it in Notepad and fill in your keys.
)
echo.
echo Setup finished.
pause
