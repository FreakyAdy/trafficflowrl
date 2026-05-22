@echo off
title 🚦 TrafficFlowRL Launcher
color 0A
setlocal

:: ─────────────────────────────────────────────
::  Set project root to the folder of this script
:: ─────────────────────────────────────────────
cd /d "%~dp0"

:MENU
cls
echo.
echo  =====================================================
echo   🚦  T R A F F I C F L O W R L   L A U N C H E R
echo  =====================================================
echo.
echo   [1]  Install / Update dependencies
echo   [2]  Train  (default settings)
echo   [3]  Train  (bonus: rush-hour + weather, 500 eps)
echo   [4]  Evaluate best checkpoint
echo   [5]  Visualise (Pygame city view)
echo   [6]  Training Dashboard (Matplotlib)
echo   [7]  Exit
echo.
echo  =====================================================
set /p CHOICE=   Select an option (1-7): 

:: ─────────────────────────────────────────────
::  Activate virtual environment if it exists
:: ─────────────────────────────────────────────
if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
) else if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)

if "%CHOICE%"=="1" goto INSTALL
if "%CHOICE%"=="2" goto TRAIN_DEFAULT
if "%CHOICE%"=="3" goto TRAIN_BONUS
if "%CHOICE%"=="4" goto EVALUATE
if "%CHOICE%"=="5" goto VISUALISE
if "%CHOICE%"=="6" goto DASHBOARD
if "%CHOICE%"=="7" goto END

echo   ⚠  Invalid choice. Please try again.
timeout /t 2 >nul
goto MENU

:: ─────────────────────────────────────────────
:INSTALL
:: ─────────────────────────────────────────────
cls
echo.
echo  [Installing dependencies from requirements.txt ...]
echo.
pip install -r requirements.txt
echo.
echo  ✅  Done! Press any key to return to menu.
pause >nul
goto MENU

:: ─────────────────────────────────────────────
:TRAIN_DEFAULT
:: ─────────────────────────────────────────────
cls
echo.
echo  [Starting training with default settings ...]
echo  (Press Ctrl+C to stop early)
echo.
python training/train.py
echo.
echo  ✅  Training finished. Press any key to return to menu.
pause >nul
goto MENU

:: ─────────────────────────────────────────────
:TRAIN_BONUS
:: ─────────────────────────────────────────────
cls
echo.
echo  [Starting training: 500 episodes, rush-hour + weather ...]
echo  (Press Ctrl+C to stop early)
echo.
python training/train.py --episodes 500 --rush-hour --weather --grid 3
echo.
echo  ✅  Training finished. Press any key to return to menu.
pause >nul
goto MENU

:: ─────────────────────────────────────────────
:EVALUATE
:: ─────────────────────────────────────────────
cls
echo.
echo  [Evaluating best checkpoint ...]
echo.
if exist "checkpoints\ppo_traffic_best.pt" (
    python training/evaluate.py --checkpoint checkpoints/ppo_traffic_best.pt --episodes 20
) else (
    echo  ⚠  No checkpoint found at checkpoints\ppo_traffic_best.pt
    echo     Train the agent first ^(option 2 or 3^).
)
echo.
echo  Press any key to return to menu.
pause >nul
goto MENU

:: ─────────────────────────────────────────────
:VISUALISE
:: ─────────────────────────────────────────────
cls
echo.
echo  [Launching Pygame city visualiser ...]
echo  Controls: [R] Reset episode  ^|  [ESC] Quit
echo.
if exist "checkpoints\ppo_traffic_best.pt" (
    python visualization/city_visualizer.py --checkpoint checkpoints/ppo_traffic_best.pt
) else (
    echo  ⚠  No checkpoint found. Running visualiser without a trained model.
    python visualization/city_visualizer.py
)
echo.
echo  Press any key to return to menu.
pause >nul
goto MENU

:: ─────────────────────────────────────────────
:DASHBOARD
:: ─────────────────────────────────────────────
cls
echo.
echo  [Opening Training Dashboard ...]
echo.
python visualization/training_dashboard.py --log-dir logs
echo.
echo  Press any key to return to menu.
pause >nul
goto MENU

:: ─────────────────────────────────────────────
:END
:: ─────────────────────────────────────────────
echo.
echo  Goodbye! 👋
timeout /t 2 >nul
endlocal
exit /b 0
