set -e
TRAIN_DIR="${1:-train_dir}"
EXP_NAME="${2:-trial}"
EXP_DIR="${TRAIN_DIR}/${EXP_NAME}"

last_iter=0
last_ckpt="weights/LC-MAPF-3M.pt" # default value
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
