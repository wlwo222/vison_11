@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (py car_inspect_gap_gui.py) || (python car_inspect_gap_gui.py)
if errorlevel 1 pause
