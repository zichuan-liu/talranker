timestamp=$(date +%s)
save_model_path=s3://finetuned/papers/$TASK_USERNAME-$timestamp/
model=Qwen/Qwen3-4B
prompt=_v2

# ============================== stage 1: warmup labels ==============================
suffix=stage1
loss=ce 
dataset=msmarco

# train:
python create_dataset.py -d $dataset -p $prompt
deepspeed --include localhost:0,1,2,3,4,5,6,7 train.py -d $dataset -t $loss -m $model --epoch 1 -bs 2 -lr 1e-6 --is_lora False


# # ============================== stage 2: grpo labels ==============================
model=checkpoints/$model/SFT-pointwise-msmarco-ce/checkpoint-3132
dataset=msmarco
reward=mse
sample_size=10000

# train:
python create_dataset.py -d $dataset -p $prompt -r searchwise
deepspeed --include localhost:0,1,2,3,4,5,6,7 train.py -d $dataset -t $reward -m $model --epoch 1 -bs 2 -lr 5e-7 -r searchwise -ms $sample_size --gradient_checkpointing True  --is_lora False
# python train.py -d $dataset -t $reward -m $model --epoch 1 -bs 4 -lr 5e-6 -r searchwise

# eval:
# suffix=stage2
# evalsets=(xxxx)
# model=checkpoints/$model/SFT-pointwise-msmarco-ce/checkpoint-3132/SFT-searchwise-msmarco-mse
# for env in "${evalsets[@]}"; do
#     MAX_HOPS=2
#     for (( hop=1; hop<=MAX_HOPS; hop++ )); do
#         echo "=== Running Hop $hop for $env ==="
#         if [ $hop -eq 1 ]; then
#             INPUT_FILE="datasets/${env}.jsonl"
#         else
#             INPUT_FILE="datasets/${env}.jsonl.${suffix}"
#         fi
#         OUTPUT_FILE="datasets/${env}.jsonl.${suffix}"
        
#         python labeling_rerun.py -i $INPUT_FILE -o $OUTPUT_FILE -m $model -p ./prompts/prompt_searchwise_v2.toml -r searchwise
#     done
# done
