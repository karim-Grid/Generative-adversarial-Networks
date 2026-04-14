@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY="
where py >nul 2>&1
if %errorlevel%==0 set "PY=py -3"

if not defined PY (
  where python >nul 2>&1
  if %errorlevel%==0 set "PY=python"
)

if not defined PY (
  echo.
  echo [ERREUR] Python introuvable.
  echo Installe Python : https://www.python.org/downloads/  ^(coche "Add to PATH"^)
  echo Puis lis SETUP_WINDOWS.md
  echo.
  pause
  exit /b 1
)

echo Python : %PY%
echo.

if not exist ".venv\Scripts\python.exe" (
  echo Creation de .venv ...
  %PY% -m venv .venv
  if errorlevel 1 (
    echo Echec de la creation du venv.
    pause
    exit /b 1
  )
)

call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip -q
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo Echec pip.
  pause
  exit /b 1
)

echo.
echo Lancement : http://localhost:8501
echo.
python -m streamlit run app.py
pause
