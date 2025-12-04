@echo off
echo Stopping Streamlit app...
powershell -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*streamlit run app.py*' } | Invoke-CimMethod -MethodName Terminate"
echo Done.
pause
