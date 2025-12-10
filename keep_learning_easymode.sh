#!/bin/bash

###############################################
# Default (script internal)
###############################################
START_NUM=41451
NUM_COPIES=4

SCRIPT_LOG_DIR="./ppo_logs_easymode"
TRAIN_EXTRA_ARGS=""    
CREATED_NUMS=()

###############################################
# Parse Args
###############################################
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --log_dir)
            SCRIPT_LOG_DIR="$2"
            shift
        ;;
        --num_envs)
            NUM_COPIES="$2"
            TRAIN_EXTRA_ARGS="$TRAIN_EXTRA_ARGS --num_envs $2"
            shift
        ;;
        *)
            TRAIN_EXTRA_ARGS="$TRAIN_EXTRA_ARGS $1"
        ;;
    esac
    shift
done

echo "============================"
echo " Supervisor Setup"
echo "============================"
echo " log_dir      = $SCRIPT_LOG_DIR"
echo " num_envs     = $NUM_COPIES"
echo " train args   = $TRAIN_EXTRA_ARGS"
echo "============================"

###############################################
# Path
###############################################
SETTINGS_DIR="/home/jonas/Documents/AirSim"
TARGET_DIR="/home/jonas/Documents/AirSim"
LINUX_SRC="/home/jonas/lai/LinuxNoEditor"
LINUX_DEST="/home/jonas/lai"

CHECKPOINT_DIR="${SCRIPT_LOG_DIR}/episode_models"
LATEST_CKPT="${CHECKPOINT_DIR}/latest.zip"

###############################################
# Build train commands
###############################################
build_train_cmd_no_resume() {
    TRAIN_CMD="python main_multi.py \
        --env_id airsim_highlevel_hover-v0 \
        --log_dir $SCRIPT_LOG_DIR \
        $TRAIN_EXTRA_ARGS"
}

build_train_cmd_resume() {
    if [ ! -f "$LATEST_CKPT" ]; then
        echo "[錯誤] 找不到 latest checkpoint：$LATEST_CKPT"
        exit 1
    fi

    TRAIN_CMD="python main_multi.py \
        --env_id airsim_highlevel_hover-v0 \
        --log_dir $SCRIPT_LOG_DIR \
        --resume $LATEST_CKPT \
        $TRAIN_EXTRA_ARGS"
}

###############################################
# 0. Training process control
###############################################

get_training_pid() {
    pgrep -f "python main_multi.py"
}

kill_training() {
    PID=$(get_training_pid)
    if [ -n "$PID" ]; then
        echo "[EXEC] kill training process PID=$PID"
        kill -9 $PID
        sleep 1
    else
        echo "[INFO] No training process to kill"
    fi
}

###############################################
# 1. Prepare AirSim
###############################################
prepare_instances() {
    echo "===== 建立 AirSim Instance ====="

    for ((i=0; i<NUM_COPIES; i++)); do
        NUM=$((START_NUM + i))
        NEW_SETTINGS="$TARGET_DIR/settings${NUM}.json"

        if [ $((i + 1)) -eq $NUM_COPIES ]; then
            SOURCE_SETTINGS="$SETTINGS_DIR/settings2.json"
        else
            SOURCE_SETTINGS="$SETTINGS_DIR/settings.json"
        fi

        cp "$SOURCE_SETTINGS" "$NEW_SETTINGS"
        sed -i "s/\"ApiServerPort\": *[0-9]\+/\"ApiServerPort\": $NUM/" "$NEW_SETTINGS"

        NEW_LINUX="$LINUX_DEST/LinuxNoEditor${NUM}"
        if [ ! -d "$NEW_LINUX" ]; then
            cp -r "$LINUX_SRC" "$NEW_LINUX"
        fi

        CREATED_NUMS+=("$NUM")
    done
}

###############################################
# 2. Start UE4 (with ECHO)
###############################################
start_all_blocks() {
    echo "===== 啟動所有 Blocks instance ====="
    NUM_COUNT=${#CREATED_NUMS[@]}

    for idx in "${!CREATED_NUMS[@]}"; do
        NUM=${CREATED_NUMS[$idx]}
        APP_DIR="$LINUX_DEST/LinuxNoEditor${NUM}"
        CMD=""
        NEW_SETTINGS="$TARGET_DIR/settings${NUM}.json"

        if [ $idx -lt $((NUM_COUNT - 1)) ]; then
            CMD="cd '$APP_DIR' && ./Blocks.sh -nullrhi -windowed -resx=640 -resy=360 -settings='$NEW_SETTINGS'"
        else 
            CMD="cd '$APP_DIR' && ./Blocks.sh -windowed -resx=640 -resy=360 -settings='$NEW_SETTINGS'"
        fi

        echo "[EXEC] $CMD"

        gnome-terminal -- bash -c "$CMD; exec bash"
        sleep 2
    done
}

###############################################
# 3. Kill UE4
###############################################
kill_all_blocks() {
    echo "[EXEC] pkill -f Blocks.sh"
    pkill -f Blocks.sh

    echo "[EXEC] pkill -f Blocks"
    pkill -f Blocks

    sleep 2
}

###############################################
# 4. Start Training (with ECHO)
###############################################
start_training() {
    echo "===== 啟動訓練 ====="
    echo "[EXEC] $TRAIN_CMD"
    gnome-terminal -- bash -c "$TRAIN_CMD; exec bash"
}

###############################################
# 5. Monitor & auto resume
###############################################
monitor_loop() {
    echo "===== 開始監控 UE4 crash ====="

    while true; do
        for NUM in "${CREATED_NUMS[@]}"; do

            if ! pgrep -f "LinuxNoEditor${NUM}/Blocks" > /dev/null 2>&1; then
                echo "[警告] UE4 Crash Detected at port=$NUM"

                kill_training         # <==== 新增
                kill_all_blocks
                start_all_blocks

                build_train_cmd_resume
                start_training

                break
            fi
        done
        sleep 2
    done
}

###############################################
# MAIN
###############################################
prepare_instances
start_all_blocks

build_train_cmd_no_resume
start_training

monitor_loop
