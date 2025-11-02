@echo off
echo Activating textok environment and running smoke test with Flickr dataset...
call conda activate textok
python scripts/run_smoke_test.py --config configs/flickr_train.yaml
pause
