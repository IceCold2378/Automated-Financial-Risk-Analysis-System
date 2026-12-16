@echo off
rem Usage: fintech up | down | status | deploy | airflow on|off|status|ui
set "script="
if "%1"=="up" set "script=aws-up.ps1"
if "%1"=="down" set "script=aws-down.ps1"
if "%1"=="status" set "script=aws-status.ps1"
if "%1"=="deploy" set "script=deploy.ps1"
if "%1"=="airflow" set "script=airflow.ps1"
if not defined script (
  echo Usage: fintech up ^| down ^| status ^| deploy ^| airflow on^|off^|status^|ui
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0%script%" %2
