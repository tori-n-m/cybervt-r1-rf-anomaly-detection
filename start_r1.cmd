@echo off
call "%LOCALAPPDATA%\radioconda\Scripts\activate.bat" "%LOCALAPPDATA%\radioconda"
if errorlevel 1 (
    echo Open a Radioconda Prompt and change to this repository.
    pause
    exit /b 1
)
cd /d "%~dp0"
echo R1 environment ready. See docs\hardware-setup.md for commands.
cmd /k
