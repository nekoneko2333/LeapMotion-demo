@echo off
chcp 65001 >nul
echo ============================================================
echo   Air Sculpting - 3D 空中建模系统
echo ============================================================
echo.

:: 激活 conda 环境
call conda activate leap

:: 运行主程序
python main.py

:: 暂停以查看输出
pause
