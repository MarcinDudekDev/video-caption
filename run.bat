@echo off
REM Video Caption - Windows launcher
REM Usage: run.bat <video_file_or_url> [extra args]
REM Example: run.bat myvideo.mp4 --vision-model qwen3-vl:32b --serve
REM Example: run.bat myvideo.mp4 --vision-model qwen3-vl:32b --skip-audio --serve

set SCRIPT_DIR=%~dp0
python "%SCRIPT_DIR%caption.py" %*
