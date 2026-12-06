@echo off
rem Okno startowe RPGGame: wybor parametrow sesji i start gry (dwuklik w Eksploratorze).
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" -m src.launcher
) else (
    start "" pythonw -m src.launcher
)
