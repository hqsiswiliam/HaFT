# The released SFT records are identical in the original sft_inst and
# sft_llama3 folders. Use one verified materialized copy.
dataset_map = {
    "sft_inst": "data_file/sft_llama3",
    "common_170k": "data_file/llm_adapt/commonsense_170k",
}
