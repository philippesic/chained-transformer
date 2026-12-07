set -euo pipefail
cd /home/philip/chained-transformer
ARM=$1
LR=$2
NAME=$ARM-$LR
R=artifacts/b5/runs/$NAME
mkdir -p $R
if [ "$ARM" = routed ]; then
  ARGS="--arm full --only-mode code --data artifacts/b5/slice-target --steps 256"
else
  ARGS="--arm sft --data artifacts/b5/slice-plain --steps 512"
fi
if [ ! -f $R/model/config.json ]; then
  uv run --locked --no-sync python -m tools.train_save $ARGS --save $R/model --out $R/train \
    --grad-accum 32 --seq-len 4096 --micro-tokens 4096 --lr $LR --warmup 10 --seed 0
fi
uv run --locked --no-sync python -m evals.run --model $R/model --benchmarks codebank \
  --source codebank=artifacts/code-bank/evalset-dev.jsonl --samples 2 --temperature 0.7 \
  --top-p 0.8 --top-k 20 --no-thinking --max-new-tokens 3000 --decode graph --batch-size auto \
  --resume --out $R/dev
echo "arm $NAME complete"
