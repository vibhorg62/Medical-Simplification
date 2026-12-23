@echo off
title MedSimplify Launcher
echo ========================================================
echo        Starting MedSimplify Research Prototype
echo ========================================================
echo.

echo [1/2] Starting Backend Server (FastAPI + Fine-Tuned BART-Base)...
echo       Please wait: Model weights (~558MB) are loaded on startup (~10-15s).
start "MedSimplify Backend (FastAPI :8000)" cmd /k "cd /d %~dp0backend && python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload"

timeout /t 5 /nobreak >nul

echo [2/2] Starting Frontend Web App (React + Vite)...
start "MedSimplify Frontend (Vite :5173)" cmd /k "cd /d %~dp0frontend && npm run dev"

timeout /t 3 /nobreak >nul

echo Opening MedSimplify in your default browser...
start http://localhost:5173/

echo.
echo ========================================================
echo   MedSimplify is now launching!
echo   - Frontend Web App:  http://localhost:5173/
echo   - Backend API Docs:  http://127.0.0.1:8000/docs
echo.
echo   Note:
echo   1. The backend loads the fine-tuned BART-Base model into RAM.
echo   2. The header pill will show "Connecting..." for ~10-15s,
echo      then automatically turn green ("Fine-tuned / CPU").
echo   3. Keep both command windows open while testing.
echo ========================================================
pause
