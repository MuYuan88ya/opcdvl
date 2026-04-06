#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash ./scripts/mm_consolidate.sh [options] [hydra_overrides...]

Data options:
  --data_dir DIR
  --train_files FILE
  --val_files FILE
  --skip_validate_dataset
  --prompt_key KEY
  --image_key KEY
  --crop_image_key KEY
  --privileged_mode MODE
  --exp_path PATH

Training options:
  --model PATH
  --ref_model_path PATH
  --exp_name NAME
  --project_name NAME
  --train_batch_size N
  --val_batch_size N
  --max_prompt_length N
  --max_response_length N
  --actor_lr FLOAT
  --total_training_steps N
  --save_freq N
  --test_freq N
  --nnodes N
  --n_gpus_per_node N
  --rollout_n N
  --kl_loss_type TYPE
  --kl_topk N
  --kl_renorm_topk BOOL
  --experience_max_length N
  -h, --help

Examples:
  bash ./scripts/mm_consolidate.sh \
    --model Qwen/Qwen2.5-VL-3B-Instruct \
    --exp_name opcdvl-crop \
    --data_dir ./data/muyuho/opcdmini

  bash ./scripts/mm_consolidate.sh \
    --model Qwen/Qwen2.5-VL-3B-Instruct \
    --exp_name opcdvl-system \
    --data_dir ./data/muyuho/opcdmini \
    --image_key original_images \
    --privileged_mode system_prompt \
    --exp_path ./system_prompts/teacher.txt
EOF
}

project_dir() {
  cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd
}

to_python_path() {
  local path_value="$1"
  if command -v cygpath >/dev/null 2>&1; then
    cygpath -m "${path_value}"
    return 0
  fi
  printf '%s\n' "${path_value}"
}

default_data_dir() {
  local project_dir="$1"
  printf '%s\n' "${project_dir}/data/muyuho/opcdmini"
}

setup_runtime_env() {
  export NCCL_TIMEOUT=36000
  export TOKENIZERS_PARALLELISM=true
  export WANDB_INIT_TIMEOUT=600
  export WANDB_RESUME=never
  export HYDRA_FULL_ERROR=1
}

init_defaults() {
  PROJECT_DIR="$(project_dir)"
  PYTHON_BIN="${PYTHON:-python}"
  PROJECT_DIR_PY="$(to_python_path "${PROJECT_DIR}")"

  MODEL_PATH=""
  REF_MODEL_PATH=""
  EXP_NAME="opcdvl-qwen-vl-consolidate"
  PROJECT_NAME="${WANDB_PROJECT:-opcdvl}"

  DATA_DIR="$(default_data_dir "${PROJECT_DIR}")"
  TRAIN_FILES=""
  VAL_FILES=""
  VALIDATE_DATASET=1

  PROMPT_KEY="problem"
  IMAGE_KEY="original_images"
  CROP_IMAGE_KEY="crop_images"
  PRIVILEGED_MODE="crop"
  EXP_PATH="null"
  EXPERIENCE_MAX_LENGTH=4096

  TRAIN_BATCH_SIZE=64
  VAL_BATCH_SIZE=1
  MAX_PROMPT_LENGTH=4096
  MAX_RESPONSE_LENGTH=1024
  ROLLOUT_N=1
  ACTOR_LR=1e-6
  KL_LOSS_TYPE="full"
  KL_TOPK=256
  KL_RENORM_TOPK=False
  TOTAL_TRAINING_STEPS=50
  SAVE_FREQ=2
  TEST_FREQ=10000000000
  NNODES=1
  N_GPUS_PER_NODE=8

  HYDRA_ARGS=()
}

canonicalize_existing_file() {
  local file_path="$1"
  "${PYTHON_BIN}" -c "from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())" "${file_path}"
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --model) MODEL_PATH="$2"; shift 2 ;;
      --ref_model_path) REF_MODEL_PATH="$2"; shift 2 ;;
      --exp_name) EXP_NAME="$2"; shift 2 ;;
      --project_name) PROJECT_NAME="$2"; shift 2 ;;
      --data_dir) DATA_DIR="$2"; shift 2 ;;
      --train_files) TRAIN_FILES="$2"; shift 2 ;;
      --val_files) VAL_FILES="$2"; shift 2 ;;
      --skip_validate_dataset) VALIDATE_DATASET=0; shift 1 ;;
      --prompt_key) PROMPT_KEY="$2"; shift 2 ;;
      --image_key) IMAGE_KEY="$2"; shift 2 ;;
      --crop_image_key) CROP_IMAGE_KEY="$2"; shift 2 ;;
      --privileged_mode) PRIVILEGED_MODE="$2"; shift 2 ;;
      --exp_path) EXP_PATH="$2"; shift 2 ;;
      --experience_max_length) EXPERIENCE_MAX_LENGTH="$2"; shift 2 ;;
      --train_batch_size) TRAIN_BATCH_SIZE="$2"; shift 2 ;;
      --val_batch_size) VAL_BATCH_SIZE="$2"; shift 2 ;;
      --max_prompt_length) MAX_PROMPT_LENGTH="$2"; shift 2 ;;
      --max_response_length) MAX_RESPONSE_LENGTH="$2"; shift 2 ;;
      --rollout_n) ROLLOUT_N="$2"; shift 2 ;;
      --actor_lr) ACTOR_LR="$2"; shift 2 ;;
      --kl_loss_type) KL_LOSS_TYPE="$2"; shift 2 ;;
      --kl_topk) KL_TOPK="$2"; shift 2 ;;
      --kl_renorm_topk) KL_RENORM_TOPK="$2"; shift 2 ;;
      --total_training_steps) TOTAL_TRAINING_STEPS="$2"; shift 2 ;;
      --save_freq) SAVE_FREQ="$2"; shift 2 ;;
      --test_freq) TEST_FREQ="$2"; shift 2 ;;
      --nnodes) NNODES="$2"; shift 2 ;;
      --n_gpus_per_node) N_GPUS_PER_NODE="$2"; shift 2 ;;
      -h|--help)
        usage
        exit 0
        ;;
      --)
        shift
        HYDRA_ARGS+=("$@")
        break
        ;;
      *)
        HYDRA_ARGS+=("$1")
        shift
        ;;
    esac
  done
}

finalize_config() {
  if [[ -z "${MODEL_PATH}" ]]; then
    echo "Missing required arg: --model" >&2
    exit 1
  fi

  if [[ -z "${TRAIN_FILES}" && -z "${VAL_FILES}" ]]; then
    TRAIN_FILE="${DATA_DIR}/prepared/train.parquet"
    VAL_FILE="${DATA_DIR}/prepared/val.parquet"
  elif [[ -n "${TRAIN_FILES}" && -n "${VAL_FILES}" ]]; then
    TRAIN_FILE="${TRAIN_FILES}"
    VAL_FILE="${VAL_FILES}"
  else
    echo "--train_files and --val_files must be provided together." >&2
    exit 1
  fi

  if [[ ! -f "${TRAIN_FILE}" || ! -f "${VAL_FILE}" ]]; then
    echo "Prepared dataset not found. Expected:" >&2
    echo "  ${TRAIN_FILE}" >&2
    echo "  ${VAL_FILE}" >&2
    echo "Download the dataset first with:" >&2
    echo "  uv run --no-project --with huggingface_hub python ./tools/opcdvl_dataset_tools.py download --output-dir ./data/muyuho/opcdmini --repo-id muyuho/opcdmini" >&2
    exit 1
  fi

  TRAIN_FILE="$(canonicalize_existing_file "${TRAIN_FILE}")"
  VAL_FILE="$(canonicalize_existing_file "${VAL_FILE}")"

  if [[ "${PRIVILEGED_MODE}" != "crop" && "${PRIVILEGED_MODE}" != "system_prompt" ]]; then
    echo "Unsupported --privileged_mode: ${PRIVILEGED_MODE}" >&2
    exit 1
  fi

  if [[ "${PRIVILEGED_MODE}" == "system_prompt" && "${EXP_PATH}" == "null" ]]; then
    echo "--exp_path is required when --privileged_mode system_prompt" >&2
    exit 1
  fi

  if [[ "${EXP_PATH}" != "null" && -f "${EXP_PATH}" ]]; then
    EXP_PATH="$(canonicalize_existing_file "${EXP_PATH}")"
  fi

  REF_MODEL_PATH="${REF_MODEL_PATH:-${MODEL_PATH}}"
  TRAIN_SYSTEM_PROMPT=False
  if [[ "${PRIVILEGED_MODE}" == "system_prompt" ]]; then
    TRAIN_SYSTEM_PROMPT=True
  fi
}

validate_dataset() {
  if [[ "${VALIDATE_DATASET}" -ne 1 ]]; then
    return
  fi

  local -a tool_args=(
    --prompt-key "${PROMPT_KEY}"
    --image-key "${IMAGE_KEY}"
    --crop-image-key "${CROP_IMAGE_KEY}"
    --privileged-mode "${PRIVILEGED_MODE}"
  )

  if [[ -n "${TRAIN_FILES}" && -n "${VAL_FILES}" ]]; then
    tool_args+=(--train-file "${TRAIN_FILE}" --val-file "${VAL_FILE}")
  else
    tool_args+=(--data-dir "$(canonicalize_existing_file "${DATA_DIR}")")
  fi

  local -a cmd=()
  if "${PYTHON_BIN}" -c "import pandas, pyarrow" >/dev/null 2>&1; then
    cmd=("${PYTHON_BIN}" "${PROJECT_DIR_PY}/tools/opcdvl_dataset_tools.py" validate)
  elif command -v uv >/dev/null 2>&1; then
    cmd=(uv run --no-project --with pandas --with pyarrow python "${PROJECT_DIR_PY}/tools/opcdvl_dataset_tools.py" validate)
  else
    echo "Dataset validation requires pandas and pyarrow, or uv to provide them on demand." >&2
    exit 1
  fi

  cmd+=("${tool_args[@]}")
  "${cmd[@]}"
}

maybe_login_wandb() {
  if [[ -n "${WANDB_API_KEY:-}" ]]; then
    wandb login "${WANDB_API_KEY}"
  fi
}

launch_training() {
  local -a cmd=(
    "${PYTHON_BIN}" -m verl.trainer.main_ppo
    "data.prompt_key=${PROMPT_KEY}"
    "data.image_key=${IMAGE_KEY}"
    "data.train_files=['${TRAIN_FILE}']"
    "data.val_files=['${VAL_FILE}']"
    "data.train_batch_size=${TRAIN_BATCH_SIZE}"
    "data.val_batch_size=${VAL_BATCH_SIZE}"
    "data.max_prompt_length=${MAX_PROMPT_LENGTH}"
    "data.max_response_length=${MAX_RESPONSE_LENGTH}"
    "data.filter_overlong_prompts=True"
    "data.truncation=error"
    "data.shuffle=False"
    "actor_rollout_ref.model.path=${MODEL_PATH}"
    "actor_rollout_ref.model.ref_model_path=${REF_MODEL_PATH}"
    "actor_rollout_ref.actor.optim.lr=${ACTOR_LR}"
    "actor_rollout_ref.model.use_remove_padding=True"
    "actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_BATCH_SIZE}"
    "actor_rollout_ref.actor.use_dynamic_bsz=True"
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=20480"
    "actor_rollout_ref.rollout.max_num_batched_tokens=20480"
    "actor_rollout_ref.actor.use_kl_loss=True"
    "actor_rollout_ref.actor.kl_loss_type=${KL_LOSS_TYPE}"
    "actor_rollout_ref.actor.kl_topk=${KL_TOPK}"
    "actor_rollout_ref.actor.kl_renorm_topk=${KL_RENORM_TOPK}"
    "actor_rollout_ref.actor.profile_kl=False"
    "actor_rollout_ref.actor.ulysses_sequence_parallel_size=1"
    "actor_rollout_ref.model.enable_gradient_checkpointing=True"
    "actor_rollout_ref.actor.fsdp_config.param_offload=True"
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True"
    "actor_rollout_ref.actor.checkpoint.save_contents=['model','extra']"
    "actor_rollout_ref.rollout.tensor_model_parallel_size=1"
    "actor_rollout_ref.rollout.name=vllm"
    "actor_rollout_ref.rollout.temperature=1.0"
    "actor_rollout_ref.rollout.gpu_memory_utilization=0.8"
    "actor_rollout_ref.rollout.n=${ROLLOUT_N}"
    "actor_rollout_ref.rollout.enforce_eager=True"
    "actor_rollout_ref.rollout.free_cache_engine=True"
    "actor_rollout_ref.rollout.enable_sleep_hack=True"
    "actor_rollout_ref.ref.fsdp_config.param_offload=True"
    "trainer.stage=consolidate"
    "trainer.multimodal_enabled=True"
    "trainer.privileged_mode=${PRIVILEGED_MODE}"
    "trainer.crop_image_key=${CROP_IMAGE_KEY}"
    "trainer.use_multimodal_reward=True"
    "trainer.train_system_prompt=${TRAIN_SYSTEM_PROMPT}"
    "trainer.experience_path=${EXP_PATH}"
    "trainer.experience_max_length=${EXPERIENCE_MAX_LENGTH}"
    "trainer.val_before_train=False"
    "trainer.critic_warmup=0"
    "trainer.logger=['console','wandb']"
    "trainer.project_name=${PROJECT_NAME}"
    "trainer.experiment_name=${EXP_NAME}"
    "trainer.n_gpus_per_node=${N_GPUS_PER_NODE}"
    "trainer.nnodes=${NNODES}"
    "trainer.save_freq=${SAVE_FREQ}"
    "trainer.test_freq=${TEST_FREQ}"
    "trainer.default_hdfs_dir=null"
    "trainer.total_epochs=10000000000"
    "trainer.total_training_steps=${TOTAL_TRAINING_STEPS}"
    "trainer.default_local_dir=checkpoints/${EXP_NAME}"
  )

  cmd+=("${HYDRA_ARGS[@]}")
  (
    cd "${PROJECT_DIR}/verl"
    "${cmd[@]}"
  )
}

main() {
  setup_runtime_env
  init_defaults
  parse_args "$@"
  finalize_config
  validate_dataset
  maybe_login_wandb

  if [[ "${OMPI_COMM_WORLD_RANK:-0}" -eq 0 ]]; then
    launch_training
  else
    sleep infinity
  fi
}

main "$@"
