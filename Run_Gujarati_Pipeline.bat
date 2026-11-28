@echo off
rem Opens the Gujarati Script Pipeline window.
cd /d "%~dp0"
python Gujarati_Script_Pipeline.py
if errorlevel 1 (
    echo.
    echo The pipeline closed with an error - see above. Did you run Install.bat first?
    pause
)
