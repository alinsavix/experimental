@echo off
cd /d "%~dp0"
echo Building dist and dist-single ...
make dist dist-single
if errorlevel 1 (
  echo.
  echo build FAILED.
  pause
  exit /b 1
)
echo.
echo build complete.
echo   dist\index.html          (served build, needs assets\ folder)
echo   dist-single\index.html   (all-in-one file, works from anywhere)

pause