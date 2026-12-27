@echo off
cd /d "%~dp0"
title BridgeInspect AI - local website
echo Opening BridgeInspect AI. Keep this window open while testing.
".venv\Scripts\python.exe" -m backend.open_portal
if errorlevel 1 pause
