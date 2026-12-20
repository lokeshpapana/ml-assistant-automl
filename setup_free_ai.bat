@echo off
REM Setup script for FREE Intelligent AI Agent (Windows)

echo ========================================
echo   FREE AI Agent Setup (Windows)
echo ========================================
echo.

echo [1/4] Checking Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found! Please install Python 3.11+
    pause
    exit /b 1
)
echo OK: Python found

echo.
echo [2/4] Installing Ollama package...
pip install ollama
echo OK: Ollama package installed

echo.
echo [3/4] Enabling Intelligent Mode...
echo INTELLIGENT_MODE=true >> backend\.env
echo OK: Intelligent mode enabled in .env

echo.
echo [4/4] Setup complete!
echo.
echo ========================================
echo   Next Steps:
echo ========================================
echo.
echo Option A - Use Ollama (Recommended, Better Quality):
echo   1. Download Ollama: https://ollama.com/download
echo   2. Install and run: ollama serve
echo   3. Download model: ollama pull llama3.2:3b
echo   4. Start server: uvicorn backend.main:app --reload
echo.
echo Option B - Use Rule-Based (No Setup Needed):
echo   1. Start server: uvicorn backend.main:app --reload
echo   2. System works immediately with rule-based AI!
echo.
echo Option C - Test Now:
echo   python demo_intelligent_agent.py
echo.
echo ========================================
echo   Cost: $0.00 (Completely FREE!)
echo ========================================
pause
