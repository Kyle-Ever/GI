@echo off
cd /d "%~dp0"
echo Starting Streamlit App...
echo Browser will open at http://127.0.0.1:8502
echo Press Ctrl+C to stop
echo.
set PYTHONIOENCODING=utf-8
python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8502
pause
