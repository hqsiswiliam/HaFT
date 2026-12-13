# Distributed training configuration

DeepSpeed configuration files are grouped under `deepspeed/`. Choose a file
whose precision, ZeRO stage and offloading settings match your hardware:

```bash
MODEL=meta-llama/Llama-3.1-8B \
DS_CONFIG=configs/deepspeed/ds_config_fp16_z2.json \
bash scripts/train_sft.sh
```

`fp16` and `bf16` files select the corresponding precision. `z0`, `z1`, `z2`
and `z3` indicate the ZeRO stage. Files named `bench`, `tune` or `z3pp` are
historical alternatives, not universal training defaults. Their presence does
not establish which configuration produced a particular paper result.
