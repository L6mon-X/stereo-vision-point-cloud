@echo off
setlocal
set "RUNTIME=%~dp0.venv\Scripts\python.exe"
if exist "%RUNTIME%" goto run
set "RUNTIME=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if not exist "%RUNTIME%" goto system_python
if not exist "%~dp0..\..\.labwork\lib\" goto system_python
if not exist "%~dp0..\..\.labwork\igevlib\" goto system_python
set "PYTHONPATH=%~dp0..\..\.labwork\lib;%~dp0..\..\.labwork\igevlib"
goto run
:system_python
set "RUNTIME=python"
:run
"%RUNTIME%" -X utf8 "%~dp0start_live.py"
if errorlevel 1 pause
