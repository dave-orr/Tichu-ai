@echo off
rem dnet4: dnet3 carried on with --objective winprob (values are the change in
rem the chance of winning the game, not the round margin; train\dnet\README.md).
rem Starts from dnet3's checkpoints and pool, copied into ckpt\ and pool\ (so
rem the command line never names runs\dnet3, which would make runctl mix the
rem two runs up). The first chunk retrains only the critic. Every 25 chunks:
rem 2000 deals and 500 full-game pairs against h2 and dnet2's final player.
rem Compare with dnet3 in full games:
rem   tichu arena dnet:runs\dnet4\current\player.dnet dnet:runs\dnet3\current\player.dnet --games 1000
rem It runs its own copy of the code, tichu.exe and nets (code\), so switching
rem branches or rebuilding doesn't touch it; to set one up, copy train\dnet\*.py,
rem target\release\tichu.exe, nets\winprob.bin and nets\dnet2-c999.dnet there.
rem Start, pause and stop it with runctl (runctl.cmd start dnet4); the task
rem tichu-dnet4 starts it at logon. Rerunning this file resumes after the last
rem finished chunk; a crash is retried after 90 s.
cd /d "%~dp0..\.."
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
set R=runs\dnet4
:again
echo ==== %DATE% %TIME% loop.py start >> %R%\console.txt
python -u %R%\code\train\dnet\loop.py --dir %R% --tichu %R%\code\tichu.exe --objective winprob --pg --chunks 2000 ^
  --lr 1.5e-4 5e-5 --lr-chunks 2000 --entropy 0.01 0.005 --entropy-chunks 2000 --seed-base 200000 ^
  --sampler-every 4 --eval-every 25 --eval-vs dnet:%R%\code\nets\dnet2-c999.dnet --eval-games 500 ^
  >> %R%\console.txt 2>&1
set RC=%ERRORLEVEL%
if "%RC%"=="0" goto done
echo ---- loop.py stopped with %RC% at %DATE% %TIME%, trying again in 90 s >> %R%\console.txt
ping -n 91 127.0.0.1 > nul
goto again
:done
echo ==== loop.py exit %RC% %DATE% %TIME% >> %R%\console.txt
