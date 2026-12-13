#!/usr/bin/env bash
# Reference source recipe; unresolved historical prompt/reward mapping is
# documented in docs/TRAINING.md. This is not a verified replay of every table row.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${MODEL:?Set MODEL to a base model identifier or local directory}"
METHOD=${METHOD:-haft}
case "$METHOD" in
  haft) LR=${LR:-1e-4} ;;
  fft) : "${LR:?Set LR from the corresponding full fine-tuning run}" ;;
  *) echo "METHOD must be haft or fft" >&2; exit 2 ;;
esac
if (( ${GPUS:-8} % 8 != 0 )); then
  echo "This reference recipe needs a GPU count divisible by 8 for batch=1 and 8 generations." >&2
  exit 2
fi
COMMAND=(torchrun --nproc_per_node="${GPUS:-8}" --module training.grpo
  --model "$MODEL" --peft_type "$METHOD"
  --dataset_path data_file/rlvr/rlvr_math_l123_gold50.jsonl
  --dataset_ratio 1.0 --epoch 1
  --haft 2 --r_ab 32
  --lr "$LR" --lr_scheduler_type cosine --warmup 0.1 --weight_decay 0
  --beta 0.1 --max_grad_norm 0.3 --batch 1 --grad_acc 1
  --num_generations 8 --temperature 1.1 --top_p 0.95
  --max_prompt_length 768 --max_completion_length 384
  --target_modules q_proj,k_proj,v_proj,o_proj,up_proj,gate_proj,down_proj
  --seed 36 --output_folder "${OUTPUT:-outputs/rlvr}" --eval_strategy no)
[[ -z ${DS_CONFIG:-} ]] || COMMAND+=(--ds_config "$DS_CONFIG")
if [[ ${DRY_RUN:-0} == 1 ]]; then
  printf '%q ' "${COMMAND[@]}"; printf '\n'
else
  "${COMMAND[@]}" "$@"
fi
