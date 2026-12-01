@echo off
rem Double-click this file to open the project notebook in Jupyter.
rem On a new computer it first creates the Python environment (.venv) and installs the libraries.
cd /d "%~dp0"
title Hotel booking cancellation project

rem Some library files have very long names, and Windows refuses paths longer than 260 characters
rem unless long paths are switched on. So the project folder must sit in a short place, such as C:\ML.
set "HERE=%~dp0"
if "%HERE:~72,1%"=="" goto path_ok
reg query "HKLM\SYSTEM\CurrentControlSet\Control\FileSystem" /v LongPathsEnabled 2>nul | find "0x1" >nul && goto path_ok
echo.
echo This folder is in a place with a very long name:
echo   "%HERE%"
echo Python cannot install its libraries there. Move the whole project folder
echo to a short place such as C:\ML, then double-click Run_Project.bat again.
echo.
pause
exit /b 1
:path_ok

rem A .venv folder copied from another computer does not work here, so rebuild it.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys" >nul 2>&1
    if errorlevel 1 (
        echo The .venv folder was made on another computer. Rebuilding it for this computer...
        rmdir /s /q ".venv"
    )
)

if not exist ".venv\Scripts\python.exe" (
    echo First run on this computer: creating the Python environment...
    py -3 -m venv .venv 2>nul || python -m venv .venv
    if not exist ".venv\Scripts\python.exe" (
        echo.
        echo Python was not found on this computer.
        echo 1. Open https://www.python.org/downloads/windows/
        echo 2. Under "Python 3.14", click "Download Windows installer" for 64-bit.
        echo 3. Run it, tick "Add python.exe to PATH" at the bottom, click "Install Now".
        echo Then double-click Run_Project.bat again.
        pause
        exit /b 1
    )
)

rem Install the libraries if any of them is missing (first run, or an interrupted install).
".venv\Scripts\python.exe" -c "import numpy, pandas, sklearn, matplotlib, xgboost, notebook" >nul 2>&1
if errorlevel 1 (
    echo Installing the libraries. This needs internet and takes about 5 minutes...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r Code\requirements.txt
    if errorlevel 1 (
        echo.
        echo The libraries could not be installed. Check the internet connection and run this file again.
        pause
        exit /b 1
    )
)

echo.
echo Opening the notebook in your browser...
echo All results are already saved in it: just scroll. Keep this window open.
echo To run everything again (optional, about 20 minutes): Kernel ^> Restart Kernel and Run All Cells
echo To stop: close the browser tab, then close this window.
echo.
".venv\Scripts\python.exe" -m notebook Code\ML_Project.ipynb
pause
