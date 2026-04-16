@echo off
REM Launches ai_benchmark.py on Python 3.11 (CUDA torch build lives there).
cd /d "%~dp0"
py -3.11 ai_benchmark.py %*
pause
