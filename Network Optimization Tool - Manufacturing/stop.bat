@echo off
echo Stopping Network Optimizer server...
taskkill /f /im uvicorn.exe >nul 2>&1
taskkill /f /im python.exe /fi "WINDOWTITLE eq *uvicorn*" >nul 2>&1
echo Server stopped.
pause
