@echo off
rem dnet4: dnet3 carried on with --objective winprob (values are the change in
rem the chance of winning the game, not the round margin; train\dnet\README.md).
rem Starts from dnet3's checkpoints and pool as they are when it first runs; the
rem first chunk retrains only the critic. Every 25 chunks: 2000 deals and 500
rem full-game pairs against h2 and dnet2's final player. Compare with dnet3 in
rem full games: tichu arena dnet:runs\dnet4\current\player.dnet dnet:runs\dnet3\current\player.dnet --games 1000
rem Start, pause and stop it with runctl (runctl.cmd start dnet4). Rerunning
rem this file resumes after the last finished chunk. Build first: cargo build --release
cd /d "%~dp0..\.."
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
if not exist runs\dnet4\pool\NUL (
  mkdir runs\dnet4\pool
  copy /y runs\dnet3\pool\*.dnet runs\dnet4\pool\ >nul
)
echo ==== %DATE% %TIME% loop.py start >> runs\dnet4\console.txt
python -u train\dnet\loop.py --dir runs\dnet4 --init-dir runs\dnet3 --objective winprob --pg --chunks 2000 ^
  --lr 1.5e-4 5e-5 --lr-chunks 2000 --entropy 0.01 0.005 --entropy-chunks 2000 --seed-base 200000 ^
  --sampler-every 4 --eval-every 25 --eval-vs dnet:nets/dnet2-c999.dnet --eval-games 500 ^
  >> runs\dnet4\console.txt 2>&1
echo ==== loop.py exit %ERRORLEVEL% %DATE% %TIME% >> runs\dnet4\console.txt
