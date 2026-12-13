#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${MODEL:?Set MODEL to a base model identifier or local directory}"
METHOD=${METHOD:-haft}
case "$METHOD" in
  haft) LR=${LR:-1e-3} ;;
  fft) LR=${LR:-1e-5} ;;
  *) echo "METHOD must be haft (HaFT) or fft" >&2; exit 2 ;;
esac
COMMAND=(torchrun --nproc_per_node="${GPUS:-4}" --module training.sft
  --model_name "$MODEL" --peft_type "$METHOD" --dataset sft_inst
  --epoch 3 --batch 4 --grad_acc 1 --lr "$LR"
  --lr_scheduler_type cosine --warmup 0.1 --weight_decay 0.01
  --max_length 2048 --haft 2 --r_ab 32 --seed "${SEED:-36}"
  --target_modules q_proj,k_proj,v_proj,o_proj,up_proj,gate_proj,down_proj
  --output_folder "${OUTPUT:-outputs/sft}" --eval_strategy epoch)
[[ -z ${DS_CONFIG:-} ]] || COMMAND+=(--ds_config "$DS_CONFIG")
if [[ ${DRY_RUN:-0} == 1 ]]; then
  printf '%q ' "${COMMAND[@]}"; printf '\n'
else
  "${COMMAND[@]}" "$@"
fi
