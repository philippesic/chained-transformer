set -euo pipefail
cd /home/philip/chained-transformer
M=$1
O=$2
E="uv run --locked --no-sync python -m evals.run --model $M --greedy --decode graph --batch-size auto"
$E --benchmarks math500 --split dev --no-thinking --max-new-tokens 4096 --resume --out $O/math-plain
$E --benchmarks math500 --split dev --max-new-tokens 8192 --resume --out $O/math-think
$E --benchmarks humanevalplus --max-new-tokens 8192 --resume --out $O/he-think
echo "retention $O complete"
