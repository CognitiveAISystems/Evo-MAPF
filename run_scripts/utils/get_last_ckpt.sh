set -e
EXP_DIR="$1"

last_iter=0
last_ckpt="$PROJECT_ROOT/results/best_results/best_checkpoint.pt" # default value
for f in "$EXP_DIR"/ckpt_*.pt; do
  [[ -e "$f" ]] || continue
  iter="${f%.pt}"
  iter="${iter##*ckpt_}"
  if [[ "$iter" =~ ^[0-9]+$ ]] && (( iter > last_iter )); then
    last_iter="$iter"
    last_ckpt="$f"
  fi
done

echo "$last_ckpt"
