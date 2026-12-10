@echo off
rem dnet2: the dnet self-play + actor-critic training loop (train\dnet\loop.py --pg).
rem Start, pause and stop it with runctl ("Tichu runs" on the desktop, or
rem runctl.cmd start dnet2). Rerunning this file resumes after the last
rem finished chunk. Build first: cargo build --release
cd /d "%~dp0..\.."
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
echo ==== %DATE% %TIME% loop.py start >> runs\dnet2\console.txt
python -u train\dnet\loop.py --dir runs\dnet2 --chunks 1000 --pg >> runs\dnet2\console.txt 2>&1
echo ==== loop.py exit %ERRORLEVEL% %DATE% %TIME% >> runs\dnet2\console.txt
