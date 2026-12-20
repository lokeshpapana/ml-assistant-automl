@echo off
echo ========================================
echo   ML Assistant - Ollama Setup
echo ========================================
echo.

echo Step 1: Check if Ollama is installed...
where ollama >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Ollama is not installed!
    echo.
    echo Please install Ollama first:
    echo   1. Visit: https://ollama.ai
    echo   2. Download for Windows
    echo   3. Run the installer
    echo   4. Run this script again
    echo.
    pause
    exit /b 1
)

echo [OK] Ollama is installed!
echo.

echo Step 2: Pull llama3.2:3b model (recommended, ~2GB)...
echo This will take a few minutes depending on your internet speed...
echo.
ollama pull llama3.2:3b

if %ERRORLEVEL% EQU 0 (
    echo.
    echo [SUCCESS] Model downloaded successfully!
    echo.

    echo Step 3: Testing the model...
    echo.
    ollama run llama3.2:3b "Explain what machine learning is in one sentence." --verbose

    echo.
    echo ========================================
    echo   Setup Complete!
    echo ========================================
    echo.
    echo The intelligent AI mode is now ready!
    echo.
    echo Your .env file is already configured with:
    echo   INTELLIGENT_MODE=true
    echo   LLM_MODEL=llama3.2:3b
    echo   OLLAMA_BASE_URL=http://localhost:11434
    echo.
    echo To use it:
    echo   1. Restart your server if running
    echo   2. Create a new project
    echo   3. Watch AI reasoning in action!
    echo.
    echo Alternative models you can try:
    echo   ollama pull phi3:mini        (fastest)
    echo   ollama pull qwen2.5:3b       (best quality)
    echo.
) else (
    echo.
    echo [ERROR] Failed to download model
    echo Please check your internet connection and try again
    echo.
)

pause
