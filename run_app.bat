@echo off
REM Double-click this file to start the Bank Marketing GUI.
REM It installs the needed libraries (only the first time) and opens the app in the browser.

cd /d "%~dp0"

REM use "python" if it exists, otherwise the "py" launcher
set PY=python
where python >nul 2>nul
if errorlevel 1 set PY=py

echo Installing / checking libraries...
%PY% -m pip install --quiet pandas numpy scipy matplotlib seaborn streamlit

echo Starting the app... (close this window to stop it)
%PY% -m streamlit run app.py

pause
