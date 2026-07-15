@echo off
echo ============================================
echo   Network Optimizer v2 - Starting Server
echo ============================================
echo.

:: Check if venv exists
if not exist "venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found.
    echo Please run setup.bat first.
    pause
    exit /b 1
)

:: Activate virtual environment
call venv\Scripts\activate.bat

echo Server starting at http://localhost:8000
echo Opening browser...
echo.
echo Press Ctrl+C to stop the server.
echo ============================================

:: Open the frontend in browser after a short delay (gives server time to start)
start "" cmd /c "timeout /t 2 /nobreak >nul && start frontend_index.html"

:: Start the server (this blocks until Ctrl+C)
uvicorn main:app --host 127.0.0.1 --port 8000
