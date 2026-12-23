@echo off
title MedSimplify Backend
echo Starting MedSimplify FastAPI Backend Server...
cd /d "%~dp0backend"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
pause
