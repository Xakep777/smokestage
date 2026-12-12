@echo off
setlocal
rem Windows: double-click this file to start the program. Details: 00_START_HERE.txt
chcp 65001 >nul
cd /d "%~dp0"
title Magisterska programa 2

if not exist "%~dp0smokestage\config.py" goto not_extracted
if not exist "%~dp0scripts\launcher.py" goto not_extracted

call :find_python
if not defined PYEXE goto no_python

"%PYEXE%" %PYARG% "%~dp0scripts\launcher.py" start %*
echo.
pause
exit /b 0

:not_extracted
echo.
echo ПОМИЛКА. Схоже, файл запущено просто з ZIP-архіву, без розпакування.
echo Закрийте це вікно, натисніть на архів правою кнопкою миші і виберіть
echo «Витягти все...» / «Extract All...», потім відкрийте розпаковану теку
echo і двічі клацніть START_WINDOWS.bat уже там.
echo.
pause
exit /b 2

:no_python
echo.
echo ПОМИЛКА. Не знайдено Python 3.12.
echo 1. Завантажте Python 3.12 з офіційного сайту:
echo    https://www.python.org/downloads/release/python-31210/
echo    файл «Windows installer 64-bit».
echo 2. У першому вікні встановлювача ПОСТАВТЕ галочку «Add python.exe to PATH»
echo    і натисніть «Install Now».
echo 3. Після встановлення знову двічі клацніть START_WINDOWS.bat.
echo Докладніше — у файлі 00_START_HERE.txt.
echo.
pause
exit /b 2

:find_python
rem The new Python install manager must not try to install a runtime here (stdin is nul anyway).
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
set "PYEXE="
set "PYARG="
py -3.12 -c "import sys" <nul >nul 2>&1
if errorlevel 1 goto try_py313
set "PYEXE=py"
set "PYARG=-3.12"
goto :eof

:try_py313
py -3.13 -c "import sys" <nul >nul 2>&1
if errorlevel 1 goto try_local
set "PYEXE=py"
set "PYARG=-3.13"
goto :eof

:try_local
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PYEXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if defined PYEXE goto :eof
if exist "%ProgramFiles%\Python312\python.exe" set "PYEXE=%ProgramFiles%\Python312\python.exe"
if defined PYEXE goto :eof

python -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3, 12), (3, 13)) else 1)" <nul >nul 2>&1
if errorlevel 1 goto :eof
set "PYEXE=python"
goto :eof
