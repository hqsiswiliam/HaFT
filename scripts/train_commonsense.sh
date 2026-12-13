#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${MODEL:?Set MODEL to a base model identifier or local directory}"
METHOD=${METHOD:-haft}
case "$METHOD" in
  haft|fft) ;;
  *) echo "METHOD must be haft or fft" >&2; exit 2 ;;
esac
: "${LR:?Set LR from docs/TRAINING.md}"
: "${RANK:?Set RANK from docs/TRAINING.md}"
COMMAND=(torchrun --nproc_per_node="${GPUS:-4}" --module training.sft
  --model_name "$MODEL" --peft_type "$METHOD" --dataset common_170k
  --epoch 3 --batch "${BATCH_PER_DEVICE:-8}" --grad_acc "${GRAD_ACC:-1}"
  --lr "$LR" --lr_scheduler_type cosine --warmup 0.1 --weight_decay 0
  --max_length 1024 --haft 2 --r_ab "$RANK" --seed "${SEED:-36}"
  --target_modules q_proj,k_proj,v_proj,o_proj,up_proj,gate_proj,down_proj
  --output_folder "${OUTPUT:-outputs/commonsense_train}" --eval_strategy epoch)
[[ -z ${DS_CONFIG:-} ]] || COMMAND+=(--ds_config "$DS_CONFIG")
if [[ ${DRY_RUN:-0} == 1 ]]; then
  printf '%q ' "${COMMAND[@]}"; printf '\n'
else
  "${COMMAND[@]}" "$@"
fi
