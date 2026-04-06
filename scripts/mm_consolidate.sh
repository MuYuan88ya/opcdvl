#!/bin/bash
set -x

export NCCL_TIMEOUT=36000

ROLLOUT_N=1
KL_LOSS_TYPE=full
KL_TOPK=256
ACTOR_LR=1e-6
KL_RENORM_TOPK=False
MAX_RESPONSE_LENGTH=1024
MAX_PROMPT_LENGTH=4096
TRAIN_BATCH_SIZE=64
VAL_BATCH_SIZE=1
REF_MODEL_PATH=""
TOTAL_TRAINING_STEPS=50
SAVE_FREQ=2
NNODES=1
PROMPT_KEY=prompt
IMAGE_KEY=original_images
CROP_IMAGE_KEY=crop_images
PRIVILEGED_MODE=crop
EXP_PATH=null
EXPERIENCE_MAX_LENGTH=4096

while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL_PATH="$2"
            shift 2
            ;;
        --ref_model_path)
            REF_MODEL_PATH="$2"
            shift 2
            ;;
        --exp_name)
            EXP_NAME="$2"
            shift 2
            ;;
        --train_files)
            TRAIN_FILES="$2"
            shift 2
            ;;
        --val_files)
            VAL_FILES="$2"
            shift 2
            ;;
        --prompt_key)
            PROMPT_KEY="$2"
            shift 2
            ;;
        --image_key)
            IMAGE_KEY="$2"
            shift 2
            ;;
        --crop_image_key)
            CROP_IMAGE_KEY="$2"
            shift 2
            ;;
        --privileged_mode)
            PRIVILEGED_MODE="$2"
            shift 2
            ;;
        --exp_path)
            EXP_PATH="$2"
            shift 2
            ;;
        --experience_max_length)
            EXPERIENCE_MAX_LENGTH="$2"
            shift 2
            ;;
        --max_prompt_length)
            MAX_PROMPT_LENGTH="$2"
            shift 2
            ;;
        --max_response_length)
            MAX_RESPONSE_LENGTH="$2"
            shift 2
            ;;
        --train_batch_size)
            TRAIN_BATCH_SIZE="$2"
            shift 2
            ;;
        --val_batch_size)
            VAL_BATCH_SIZE="$2"
            shift 2
            ;;
        --nnodes)
            NNODES="$2"
            shift 2
            ;;
        --rollout_n)
            ROLLOUT_N="$2"
            shift 2
            ;;
        --kl_loss_type)
            KL_LOSS_TYPE="$2"
            shift 2
            ;;
        --kl_topk)
            KL_TOPK="$2"
            shift 2
            ;;
        --actor_lr)
            ACTOR_LR="$2"
            shift 2
            ;;
        --kl_renorm_topk)
            KL_RENORM_TOPK="$2"
            shift 2
            ;;
        --total_training_steps)
            TOTAL_TRAINING_STEPS="$2"
            shift 2
            ;;
        --save_freq)
            SAVE_FREQ="$2"
            shift 2
            ;;
        *)
            break
            ;;
    esac
done

if [[ -z "$MODEL_PATH" || -z "$EXP_NAME" || -z "$TRAIN_FILES" || -z "$VAL_FILES" ]]; then
    echo "Missing required args: --model --exp_name --train_files --val_files"
    exit 1
fi

if [[ "$PRIVILEGED_MODE" != "crop" && "$PRIVILEGED_MODE" != "system_prompt" ]]; then
    echo "Unsupported --privileged_mode: $PRIVILEGED_MODE"
    exit 1
fi

if [[ "$PRIVILEGED_MODE" == "system_prompt" && "$EXP_PATH" == "null" ]]; then
    echo "--exp_path is required when --privileged_mode system_prompt"
    exit 1
fi

TRAIN_SYSTEM_PROMPT=False
if [[ "$PRIVILEGED_MODE" == "system_prompt" ]]; then
    TRAIN_SYSTEM_PROMPT=True
fi

REF_MODEL_PATH=${REF_MODEL_PATH:-$MODEL_PATH}

export TOKENIZERS_PARALLELISM=true
export WANDB_INIT_TIMEOUT=600
export WANDB_RESUME=never
export HYDRA_FULL_ERROR=1

wandb login ${WANDB_API_KEY}

if [ "${OMPI_COMM_WORLD_RANK:-0}" -eq 0 ]; then
    python3 -m verl.trainer.main_ppo \
        data.prompt_key=${PROMPT_KEY} \
        data.image_key=${IMAGE_KEY} \
        data.train_files=${TRAIN_FILES} \
        data.val_files=${VAL_FILES} \
        data.train_batch_size=${TRAIN_BATCH_SIZE} \
        data.val_batch_size=${VAL_BATCH_SIZE} \
        data.max_prompt_length=${MAX_PROMPT_LENGTH} \
        data.max_response_length=${MAX_RESPONSE_LENGTH} \
        data.truncation=right \
        actor_rollout_ref.model.path=$MODEL_PATH \
        actor_rollout_ref.model.ref_model_path=$REF_MODEL_PATH \
        actor_rollout_ref.actor.optim.lr=${ACTOR_LR} \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_BATCH_SIZE} \
        actor_rollout_ref.actor.use_dynamic_bsz=True \
        actor_rollout_ref.actor.ppo_max_token_len_per_gpu=20480 \
        actor_rollout_ref.rollout.max_num_batched_tokens=20480 \
        actor_rollout_ref.actor.use_kl_loss=True \
        actor_rollout_ref.actor.kl_loss_type=${KL_LOSS_TYPE} \
        actor_rollout_ref.actor.kl_topk=${KL_TOPK} \
        actor_rollout_ref.actor.kl_renorm_topk=${KL_RENORM_TOPK} \
        actor_rollout_ref.actor.profile_kl=False \
        actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.fsdp_config.param_offload=True \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
        actor_rollout_ref.actor.checkpoint.save_contents="['model','extra']" \
        actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.temperature=1.0 \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
        actor_rollout_ref.rollout.n=${ROLLOUT_N} \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        trainer.stage=consolidate \
        trainer.multimodal_enabled=True \
        trainer.privileged_mode=${PRIVILEGED_MODE} \
        trainer.crop_image_key=${CROP_IMAGE_KEY} \
        trainer.use_multimodal_reward=True \
        trainer.train_system_prompt=${TRAIN_SYSTEM_PROMPT} \
        trainer.experience_path=${EXP_PATH} \
        trainer.experience_max_length=${EXPERIENCE_MAX_LENGTH} \
        trainer.val_before_train=False \
        trainer.critic_warmup=0 \
        trainer.logger=['console','wandb'] \
        trainer.project_name=${WANDB_PROJECT} \
        trainer.experiment_name=${EXP_NAME} \
        trainer.n_gpus_per_node=8 \
        trainer.nnodes=${NNODES} \
        trainer.save_freq=${SAVE_FREQ} \
        trainer.test_freq=10000000000 \
        trainer.default_hdfs_dir=null \
        trainer.total_epochs=10000000000 "${@:1}" \
        trainer.total_training_steps=${TOTAL_TRAINING_STEPS} \
        actor_rollout_ref.rollout.enforce_eager=True \
        actor_rollout_ref.rollout.free_cache_engine=True \
        actor_rollout_ref.rollout.enable_sleep_hack=True \
        trainer.default_local_dir=/tmp/${EXP_NAME}
else
    sleep infinity
fi
