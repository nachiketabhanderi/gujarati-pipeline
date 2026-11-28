@echo off
rem Gets the latest version of the Gujarati Script Pipeline.
cd /d "%~dp0"
where git >nul 2>nul || (echo Git is not installed. Install it from https://git-scm.com & pause & exit /b 1)
echo Updating...
git pull --ff-only
if errorlevel 1 (
    echo.
    echo Update FAILED. If you edited files here, ask the pipeline owner for help.
    pause
    exit /b 1
)
python -m pip install -r requirements.txt --quiet
echo.
set /p V=<VERSION
echo Done. You are on version %V%.
pause
