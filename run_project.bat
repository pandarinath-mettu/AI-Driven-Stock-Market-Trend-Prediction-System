@echo off
echo ========================================================
echo   AI-Driven Stock Trend Prediction & Recommendation
echo ========================================================
echo.
echo [1/3] Checking Dependencies...
pip install -r requirements.txt >nul 2>&1
if %errorlevel% neq 0 (
    echo Warning: Failed to install dependencies. Please run 'pip install -r requirements.txt' manually.
) else (
    echo Dependencies checked.
)
echo.

echo [2/3] Starting Backend API (Flask)...
start "Flask Backend Information API" cmd /k "python src/backend/app.py"
echo Backend Server launching in separate window...
echo Waiting 5 seconds for server to initialize...
timeout /t 5 /nobreak >nul
echo.

echo [3/3] Launching Dashboard (Streamlit)...
echo.
echo ========================================================
echo   IMPORTANT:
echo   If the browser does not open, please manually visit:
echo      http://localhost:8501
echo ========================================================
echo.
streamlit run src/frontend/dashboard.py
pause
