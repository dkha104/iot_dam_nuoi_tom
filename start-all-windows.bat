@echo off
chcp 65001 >nul
cd /d "%~dp0"

where node >nul 2>nul
if errorlevel 1 (
  echo Can cai Node.js 22 tro len, khuyen dung Node.js 24 LTS.
  pause
  exit /b 1
)

if not exist node_modules (
  call npm ci
  if errorlevel 1 (
    pause
    exit /b 1
  )
)

set "NGROK_DOMAIN="
if exist .env (
  for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
    if /i "%%A"=="NGROK_DOMAIN" set "NGROK_DOMAIN=%%B"
  )
)

echo [1/3] Dang mo AoTom Nexus Web Server (http://localhost:3000)...
start "AoTom Web (:3000)" cmd /k "cd /d "%~dp0" && npm start"

where python >nul 2>nul
if not errorlevel 1 (
  echo [2/3] Dang mo dich vu AI nhan dien nguoi (127.0.0.1:5000)...
  start "AoTom AI (:5000)" cmd /k "cd /d "%~dp0" && npm run ai"
) else (
  echo [2/3] Bo qua AI: khong tim thay Python trong PATH.
)

if not "%NGROK_DOMAIN%"=="" (
  set "NGROK_EXE="
  for /f "delims=" %%I in ('where ngrok 2^>nul') do if not defined NGROK_EXE set "NGROK_EXE=%%I"
  if not defined NGROK_EXE (
    for /f "delims=" %%I in ('dir /b /s "%LOCALAPPDATA%\Microsoft\WinGet\Packages\ngrok.exe" 2^>nul') do if not defined NGROK_EXE set "NGROK_EXE=%%I"
  )
  if defined NGROK_EXE (
    echo [3/3] Dang mo Ngrok HTTPS co dinh: https://%NGROK_DOMAIN%
    start "AoTom Ngrok (HTTPS)" cmd /k ""%NGROK_EXE%" http 3000 --url https://%NGROK_DOMAIN%"
  ) else (
    echo [3/3] Khong tim thay ngrok.exe. Cai bang: winget install Ngrok.Ngrok
  )
) else (
  echo [3/3] Chua dat NGROK_DOMAIN trong .env (chi chay noi bo).
)

echo.
echo Hoan tat! Mo web tren may tinh: http://localhost:3000
if not "%NGROK_DOMAIN%"=="" echo Hoac mo app tren dien thoai: https://%NGROK_DOMAIN%
timeout /t 5 >nul
