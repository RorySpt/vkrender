@echo off
rem Builds the third-party set vkengine consumes into binaries\third_party.
rem
rem A wrapper and nothing more: the work is in third_party\build.py, which setup.sh runs
rem too, so the two platforms cannot drift apart. This file only locates an interpreter, because
rem "python" and the "py" launcher are not interchangeable on Windows -- a machine can have the
rem launcher without python.exe on PATH, and vice versa.
setlocal

set "PYTHON="
where py >nul 2>nul && set "PYTHON=py -3"
if not defined PYTHON (
    where python >nul 2>nul && set "PYTHON=python"
)

if not defined PYTHON (
    echo setup.bat: no Python interpreter found on PATH. 1>&2
    echo   Install Python 3.8 or newer and run this again, or invoke the script directly: 1>&2
    echo     python third_party\build.py 1>&2
    exit /b 1
)

%PYTHON% "%~dp0third_party\build.py" %*
exit /b %ERRORLEVEL%
