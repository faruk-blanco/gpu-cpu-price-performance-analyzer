@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================
echo   Subir cambios a GitHub
echo ============================================
echo.

git rev-parse --is-inside-work-tree >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Esta carpeta no esta conectada a un repositorio Git.
    pause
    exit /b 1
)

echo Cambios detectados:
git status -s
echo.

git add .

set "BLOCKED=0"
git diff --cached --name-only | findstr /i /c:"secrets.toml" >nul && set "BLOCKED=1"
git diff --cached --name-only | findstr /i /r "\.env$" >nul && set "BLOCKED=1"
git diff --cached --name-only | findstr /i /b /c:".venv/" >nul && set "BLOCKED=1"
if "%BLOCKED%"=="1" (
    echo [SEGURIDAD] Se detecto .venv, .env o secrets.toml.
    echo Subida cancelada para no filtrar claves ni tu entorno virtual.
    git reset >nul
    pause
    exit /b 1
)

git diff --cached --quiet
if not errorlevel 1 (
    echo No hay cambios nuevos para guardar. Comprobando si falta subir commits...
    goto :push_step
)

set "MSG="
set /p "MSG=Mensaje del commit (Enter = fecha automatica): "
if not defined MSG (
    for /f "usebackq delims=" %%I in (`powershell -NoProfile -Command "Get-Date -Format 'yyyy-MM-dd HH:mm'"`) do set "MSG=Actualizacion %%I"
)

git commit -m "%MSG%"
if errorlevel 1 (
    echo [ERROR] No se pudo crear el commit.
    pause
    exit /b 1
)

:push_step
echo.
echo Subiendo a GitHub...
git push
if errorlevel 1 (
    echo.
    echo [AVISO] git push fallo. Revisa tu conexion, si falta hacer "git pull --rebase"
    echo o si es la primera vez, usa: git push -u origin main
    pause
    exit /b 1
)

echo.
echo [OK] Todo quedo actualizado en GitHub.
pause