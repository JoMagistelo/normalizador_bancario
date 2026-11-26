@echo off
cd /d "%~dp0"
py normalizador_pdf_bancario.py
if errorlevel 1 pause
