@echo off
setlocal
set "PYTHONUTF8=1"
title Inkling 2 Mini Local AI Control TUI
cd /d "%~dp0"
if defined STRATA_PYTHON (
  "%STRATA_PYTHON%" "%~dp0src\inkling_tui.py" %*
) else (
  python "%~dp0src\inkling_tui.py" %*
)
endlocal
