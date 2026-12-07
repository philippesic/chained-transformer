set -euo pipefail
cd /home/philip/chained-transformer
M=$1
O=$2
S="--samples 4 --temperature 0.7 --top-p 0.8 --top-k 20 --no-thinking --decode graph --batch-size auto --resume"
uv run --locked --no-sync python -m evals.run --model $M --benchmarks humanevalplus mbppplus $S --max-new-tokens 4096 --out $O/primary
uv run --locked --no-sync python -m evals.run --model $M --benchmarks codebank --source codebank=artifacts/code-bank/evalset-heldout.jsonl $S --max-new-tokens 3000 --out $O/heldout
bash artifacts/b5/retention.sh $M $O/retention
echo "final $O complete"
