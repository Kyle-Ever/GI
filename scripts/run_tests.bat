@echo off
chcp 65001 > nul
echo ========================================
echo 棚前消費者行動分析システム
echo 単体テスト実行
echo ========================================
echo.

echo テスト実行中...
echo.

set PYTHONIOENCODING=utf-8
python test_modules.py

if %ERRORLEVEL% EQU 0 (
    echo.
    echo ========================================
    echo テスト成功！
    echo ========================================
) else (
    echo.
    echo ========================================
    echo テスト失敗
    echo ========================================
)

echo.
pause
