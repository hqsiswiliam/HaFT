#!/usr/bin/env bash
# Explicit v3 manuscript settings; see docs/EVALUATION.md for historical caveats.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${MODEL:?Set MODEL to an HF-format base, FFT, or merged HaFT model}"
OUTPUT=${OUTPUT:-outputs/ifeval}
BATCH_SIZE=${BATCH_SIZE:-auto}
MODEL_ARGS="pretrained=${MODEL},add_bos_token=True"
[[ -z ${TOKENIZER:-} ]] || MODEL_ARGS+=",tokenizer=${TOKENIZER}"
COMMAND=(python -m lm_eval --model hf --model_args "$MODEL_ARGS"
  --tasks ifeval --num_fewshot 0 --apply_chat_template
  --gen_kwargs "do_sample=True,temperature=1.0,top_p=1.0,max_new_tokens=512"
  --batch_size "$BATCH_SIZE" --seed "0,1234,1234,1234"
  --output_path "$OUTPUT" --log_samples)
if [[ ${DRY_RUN:-0} == 1 ]]; then
  printf '%q ' "${COMMAND[@]}"
  printf '\n'
else
  "${COMMAND[@]}" "$@"
fi
