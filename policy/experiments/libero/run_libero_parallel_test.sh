#!/bin/bash

# This script runs LIBERO evaluation tasks in parallel.
# v3: dynamic GPU load management.

run_libero_eval() {
    local task_list_file=$1
    echo "task_file: $task_list_file"

    require_non_empty() {
        local var_name="$1"
        local var_val="${!var_name}"
        if [ -z "$var_val" ]; then
            echo "Error: required variable $var_name is not set"
            exit 1
        fi
    }
    
    # Basic configuration
    ROOT_DIR=${ROOT_DIR:-"$(pwd)"}
    export ROOT_DIR
    # Generate a unique run_id
    RUN_ID=${RUN_ID:-"eval_$(date +%Y%m%d_%H%M%S)"}
    export RUN_ID
    OUTPUT_DIR=${OUTPUT_DIR:-"$ROOT_DIR/evaluate_results/$RUN_ID"}
    export OUTPUT_DIR  # Use run_id as the output subdirectory
    SESSION_NAME="${TMUX_SESSION_NAME:-libero_test_v3}"
    EXP_NAME=${EXP_NAME:-""}
    export EXP_NAME
    CONDA_ENV=${CONDA_ENV:-""}
    PYTHON_BIN=${PYTHON_BIN:-"python"}
    WORKER_LD_LIBRARY_PATH=${WORKER_LD_LIBRARY_PATH:-"${LD_LIBRARY_PATH:-}"}
    export MUJOCO_GL="${MUJOCO_GL:-egl}"
    export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
    export CONDA_ENV PYTHON_BIN WORKER_LD_LIBRARY_PATH MUJOCO_GL PYOPENGL_PLATFORM

    echo "EXP_NAME: $EXP_NAME"
    echo "CONDA_ENV: $CONDA_ENV"
    echo "PYTHON_BIN: $PYTHON_BIN"
    echo "LIBERO_CONFIG_PATH: ${LIBERO_CONFIG_PATH:-}"
    echo "WORKER_LD_LIBRARY_PATH: ${WORKER_LD_LIBRARY_PATH:-}"
    echo "MUJOCO_GL: $MUJOCO_GL"
    echo "PYOPENGL_PLATFORM: $PYOPENGL_PLATFORM"
    
    # Create the output directory
    mkdir -p "$OUTPUT_DIR"
    echo "Evaluation results will be saved to: $OUTPUT_DIR"

    # Copy task_list_file into OUTPUT_DIR
    cp "$task_list_file" "$OUTPUT_DIR/"
    task_list_file="$OUTPUT_DIR/$(basename $task_list_file)"
    echo "Task list file copied to: $task_list_file"
    
    # GPU and tmux configuration
    if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
        # If CUDA_VISIBLE_DEVICES is not set, require NUM_GPUS explicitly
        require_non_empty "NUM_GPUS"
        AVAILABLE_GPUS=$(seq 0 $((NUM_GPUS-1)) | tr '\n' ',' | sed 's/,$//')
    else
        # If CUDA_VISIBLE_DEVICES is set, parse the visible GPUs
        AVAILABLE_GPUS=$CUDA_VISIBLE_DEVICES
        NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
    fi
    export NUM_GPUS
    echo "NUM_GPUS: $NUM_GPUS, AVAILABLE_GPUS: $AVAILABLE_GPUS"

    # Convert AVAILABLE_GPUS to an array
    IFS=',' read -r -a GPU_ARRAY <<< "$AVAILABLE_GPUS"

    require_non_empty "MAX_TASKS_PER_GPU"
    require_non_empty "NUM_TRIALS"
    STOP_ON_TASK_FAILURE=${STOP_ON_TASK_FAILURE:-0}
    MAX_TASK_RETRIES=${MAX_TASK_RETRIES:-2}
    EVAL_STALE_SECONDS=${EVAL_STALE_SECONDS:-900}
    RESUME_COMPLETED_RESULTS=${RESUME_COMPLETED_RESULTS:-1}
    TMUX_GRID_ROWS=${TMUX_GRID_ROWS:-1}
    TMUX_GRID_COLS=${TMUX_GRID_COLS:-$((MAX_TASKS_PER_GPU + 1))}
    GRID_ROWS=$TMUX_GRID_ROWS
    GRID_COLS=$TMUX_GRID_COLS
    MAX_PANES=$((GRID_ROWS * GRID_COLS - 1))
    if [ "$MAX_PANES" -le 0 ]; then
        echo "Error: invalid tmux grid configuration, TMUX_GRID_ROWS=$TMUX_GRID_ROWS TMUX_GRID_COLS=$TMUX_GRID_COLS"
        exit 1
    fi
    
    # GPU load tracking files
    GPU_LOAD_FILE="$OUTPUT_DIR/gpu_load.txt"
    TASK_GPU_MAP_FILE="$OUTPUT_DIR/task_gpu_map.txt"
    TASK_STATUS_DIR="$OUTPUT_DIR/task_status"
    TASK_LOG_DIR="$OUTPUT_DIR/task_logs"
    FAILED_TASKS_FILE="$OUTPUT_DIR/failed_tasks.txt"
    TASK_RETRY_FILE="$OUTPUT_DIR/task_retries.txt"

    mkdir -p "$TASK_STATUS_DIR" "$TASK_LOG_DIR"
    : > "$FAILED_TASKS_FILE"
    : > "$TASK_RETRY_FILE"
    
    # Initialize GPU load tracking
    init_gpu_load_tracking() {
        # Initialize the current task count of each GPU to 0
        > "$GPU_LOAD_FILE"
        > "$TASK_GPU_MAP_FILE"
        for gpu in "${GPU_ARRAY[@]}"; do
            echo "$gpu:0" >> "$GPU_LOAD_FILE"
        done
        echo "GPU load tracking initialized: $GPU_LOAD_FILE"
    }
    
    # Get the current GPU load
    get_gpu_load() {
        local gpu_id=$1
        local load=$(grep "^$gpu_id:" "$GPU_LOAD_FILE" | cut -d: -f2)
        echo "${load:-0}"
    }
    
    # Update GPU load
    update_gpu_load() {
        local gpu_id=$1
        local new_load=$2
        # Use a temporary file to keep the update atomic
        local temp_file="$GPU_LOAD_FILE.tmp"
        
        # Check whether the file exists first
        if [ -f "$GPU_LOAD_FILE" ]; then
            # Remove the old record and keep records for other GPUs
            grep -v "^${gpu_id}:" "$GPU_LOAD_FILE" > "$temp_file" 2>/dev/null || true
        else
            > "$temp_file"
        fi
        
        # Add the new record
        echo "${gpu_id}:${new_load}" >> "$temp_file"
        mv "$temp_file" "$GPU_LOAD_FILE"
    }
    
    # Increment GPU load
    increment_gpu_load() {
        local gpu_id=$1
        local current_load=$(get_gpu_load $gpu_id)
        local new_load=$((current_load + 1))
        update_gpu_load $gpu_id $new_load
        echo $new_load
    }
    
    # Decrement GPU load
    decrement_gpu_load() {
        local gpu_id=$1
        local current_load=$(get_gpu_load $gpu_id)
        local new_load=$((current_load - 1))
        [ $new_load -lt 0 ] && new_load=0
        update_gpu_load $gpu_id $new_load
        echo $new_load
    }
    
    # Find the least-loaded GPU
    find_least_loaded_gpu() {
        local min_load=999999
        local best_gpu=""
        for gpu in "${GPU_ARRAY[@]}"; do
            local load=$(get_gpu_load $gpu)
            if [ $load -lt $min_load ] && [ $load -lt $MAX_TASKS_PER_GPU ]; then
                min_load=$load
                best_gpu=$gpu
            fi
        done
        echo $best_gpu
    }
    
    # Show GPU load status
    show_gpu_status() {
        echo "=== GPU Load Status ==="
        for gpu in "${GPU_ARRAY[@]}"; do
            local load=$(get_gpu_load $gpu)
            local percentage=$((load * 100 / MAX_TASKS_PER_GPU))
            printf "GPU %s: %d/%d tasks (%d%%)\n" "$gpu" "$load" "$MAX_TASKS_PER_GPU" "$percentage"
        done
        echo "=================="
    }
    
    # Debug helper: show the currently running tasks
    show_debug_info() {
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Debug Info ==="
        
        # Show the GPU load file contents
        if [ -f "$GPU_LOAD_FILE" ]; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU load file contents:"
            cat "$GPU_LOAD_FILE" | while IFS=: read gpu load; do
                echo "[$(date '+%Y-%m-%d %H:%M:%S')]   GPU$gpu: $load"
            done
        fi
        
        # Show the task mapping file contents
        if [ -f "$TASK_GPU_MAP_FILE" ]; then
            local map_count=$(wc -l < "$TASK_GPU_MAP_FILE" 2>/dev/null || echo 0)
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Number of running tasks: $map_count"
            if [ $map_count -gt 0 ]; then
                echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running tasks:"
                cat "$TASK_GPU_MAP_FILE" | while IFS=: read task_info gpu_id; do
                    echo "[$(date '+%Y-%m-%d %H:%M:%S')]   $task_info -> GPU$gpu_id"
                done
            fi
        fi
        
        # Show the number of pending tasks
        if [ -f "$PENDING_TASKS_FILE" ]; then
            local pending_count=$(wc -l < "$PENDING_TASKS_FILE" 2>/dev/null || echo 0)
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Number of pending tasks: $pending_count"
        fi

        if [ -f "$FAILED_TASKS_FILE" ]; then
            local failed_count=$(wc -l < "$FAILED_TASKS_FILE" 2>/dev/null || echo 0)
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Number of failed tasks: $failed_count"
        fi
        
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] ==================="
    }
    
    # Record the task-to-GPU mapping
    record_task_gpu_mapping() {
        local suite=$1
        local task_id=$2
        local gpu_id=$3
        echo "$suite,$task_id:$gpu_id" >> "$TASK_GPU_MAP_FILE"
    }
    
    # Get the GPU assigned to a task
    get_task_gpu() {
        local suite=$1
        local task_id=$2
        local mapping=$(grep "^$suite,$task_id:" "$TASK_GPU_MAP_FILE" | cut -d: -f2)
        echo "${mapping:-}"
    }
    
    # Remove the task-to-GPU mapping
    remove_task_gpu_mapping() {
        local suite=$1
        local task_id=$2
        local temp_file="$TASK_GPU_MAP_FILE.tmp"
        grep -v "^$suite,$task_id:" "$TASK_GPU_MAP_FILE" > "$temp_file" 2>/dev/null || true
        mv "$temp_file" "$TASK_GPU_MAP_FILE"
    }

    append_unique_pending_task() {
        local suite=$1
        local task_id=$2
        local task_key="$suite,$task_id"
        if [ ! -f "$PENDING_TASKS_FILE" ] || ! grep -qxF "$task_key" "$PENDING_TASKS_FILE"; then
            echo "$task_key" >> "$PENDING_TASKS_FILE"
        fi
    }

    task_result_exists() {
        local suite=$1
        local task_id=$2
        compgen -G "$OUTPUT_DIR/$suite/gpu*_task${task_id}_results.json" > /dev/null
    }

    get_task_retry_count() {
        local suite=$1
        local task_id=$2
        local task_key="$suite,$task_id"
        local count
        count=$(grep "^$task_key:" "$TASK_RETRY_FILE" 2>/dev/null | tail -1 | cut -d: -f2)
        echo "${count:-0}"
    }

    set_task_retry_count() {
        local suite=$1
        local task_id=$2
        local count=$3
        local task_key="$suite,$task_id"
        local temp_file="$TASK_RETRY_FILE.tmp"
        grep -v "^$task_key:" "$TASK_RETRY_FILE" > "$temp_file" 2>/dev/null || true
        echo "$task_key:$count" >> "$temp_file"
        mv "$temp_file" "$TASK_RETRY_FILE"
    }

    retry_or_fail_task() {
        local suite=$1
        local task_id=$2
        local gpu_id=$3
        local return_code=$4
        local log_file=$5
        local reason=$6

        local retry_count
        retry_count=$(get_task_retry_count "$suite" "$task_id")
        retry_count=$((retry_count + 1))
        set_task_retry_count "$suite" "$task_id" "$retry_count"

        if [ "$retry_count" -le "$MAX_TASK_RETRIES" ]; then
            append_unique_pending_task "$suite" "$task_id"
            ((NEW_RETRY_COUNT++))
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Task will retry: $suite task_id=$task_id reason=$reason rc=$return_code retry=$retry_count/$MAX_TASK_RETRIES log=$log_file"
        else
            mark_task_failed "$suite" "$task_id" "$gpu_id" "$return_code" "$log_file"
            ((NEW_FAILURE_COUNT++))
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Task failed permanently: $suite task_id=$task_id reason=$reason rc=$return_code retry=$retry_count/$MAX_TASK_RETRIES GPU$gpu_id"
        fi
    }

    mark_task_failed() {
        local suite=$1
        local task_id=$2
        local gpu_id=$3
        local return_code=$4
        local log_file=$5
        local timestamp=$(date '+%Y-%m-%d %H:%M:%S')
        echo "$timestamp,$suite,$task_id,gpu=$gpu_id,rc=$return_code,log=$log_file" >> "$FAILED_TASKS_FILE"
    }
    
    # Checkpoint and config
    CKPT=${CKPT:-""}
    export CKPT
    CONFIG=${CONFIG:-""}
    require_non_empty "CKPT"
    require_non_empty "CONFIG"
    # Normalize CONFIG to task/config_name.yaml
    CONFIG="${CONFIG#configs/}" # delete prefix configs/
    CONFIG="${CONFIG#task/}" # delete prefix task/
    CONFIG="${CONFIG%.yaml}" # delete suffix .yaml
    export CONFIG

    echo "CKPT: $CKPT"
    echo "CONFIG: $CONFIG"
    echo "ROOT_DIR: $ROOT_DIR"
    echo "NUM_GPUS: $NUM_GPUS"
    echo "MAX_TASKS_PER_GPU: $MAX_TASKS_PER_GPU"
    echo "STOP_ON_TASK_FAILURE: $STOP_ON_TASK_FAILURE"
    echo "MAX_TASK_RETRIES: $MAX_TASK_RETRIES"
    echo "EVAL_STALE_SECONDS: $EVAL_STALE_SECONDS"
    echo "RESUME_COMPLETED_RESULTS: $RESUME_COMPLETED_RESULTS"
    
    # Initialize GPU load tracking
    init_gpu_load_tracking

    # Check for an existing tmux session
    if tmux has-session -t $SESSION_NAME 2>/dev/null; then
        # If the session exists, delete it
        tmux kill-session -t $SESSION_NAME
        echo "Session '$SESSION_NAME' has been deleted"
    fi

    # Create a new detached session
    tmux new-session -d -s $SESSION_NAME
    for env_name in RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT PET_NNODES PET_NODE_RANK PET_WORLD_SIZE PET_MASTER_ADDR PET_MASTER_PORT; do
        tmux set-environment -t $SESSION_NAME -gu "$env_name" 2>/dev/null || true
    done

    # Create the grid layout
    create_grid_layout() {
        local window=$1
        if [ $window -gt 0 ]; then
            # Check whether the window exists
            if ! tmux list-windows -t $SESSION_NAME | grep -q "^$window:"; then
                tmux new-window -t $SESSION_NAME:$window
            fi
        fi
        
        # Get the current number of panes in the window
        local pane_count=$(tmux list-panes -t $SESSION_NAME:$window | wc -l)
        
        # Only create new panes if the current count is below the target count
        for ((i=pane_count; i<GRID_ROWS*GRID_COLS-1; i++)); do
            tmux split-window -t $SESSION_NAME:$window
            tmux select-layout -t $SESSION_NAME:$window tiled
        done
    }
    
    # Create the first window layout
    create_grid_layout 0
    
    # Global pane counter
    NEXT_PANE_INDEX=0
    
    # Helper to ensure a window and pane exist
    ensure_pane_exists() {
        local window_id=$1
        local pane_id=$2
        
        # Ensure the window exists
        if [ $window_id -gt 0 ]; then
            if ! tmux list-windows -t $SESSION_NAME | grep -q "^$window_id:" 2>/dev/null; then
                tmux new-window -t $SESSION_NAME:$window_id 2>/dev/null
                create_grid_layout $window_id
            fi
        fi
        
        # If this is the first pane of a non-zero window, ensure the grid is created
        if [ $pane_id -eq 0 ] && [ $window_id -gt 0 ]; then
            create_grid_layout $window_id
        fi
    }
    
    # Launch a single task.
    # Pane assignment is handled outside this function.
    launch_task_on_pane() {
        local suite=$1
        local task_id=$2
        local gpu_id=$3
        local pane_info=$4
        local status_file="$TASK_STATUS_DIR/${suite}_task${task_id}.status"
        local result_file="$OUTPUT_DIR/$suite/gpu${gpu_id}_task${task_id}_results.json"
        local log_file="$TASK_LOG_DIR/${suite}_task${task_id}_gpu${gpu_id}.log"
        local worker_script="$TASK_STATUS_DIR/${suite}_task${task_id}_gpu${gpu_id}.sh"
        
        rm -f "$status_file"
        : > "$log_file"
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Launching task: $suite task_id=$task_id on GPU$gpu_id pane $pane_info"

        worker_setup="unset RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT PET_NNODES PET_NODE_RANK PET_WORLD_SIZE PET_MASTER_ADDR PET_MASTER_PORT"
        if [ -n "$CONDA_ENV" ]; then
            worker_setup="$worker_setup && source '${CONDA_SH:?Set CONDA_SH when CONDA_ENV is used}' && conda activate $CONDA_ENV"
        fi
        worker_setup="$worker_setup && cd $ROOT_DIR && export EXP_NAME=$EXP_NAME"
        worker_setup="$worker_setup && export MUJOCO_GL=$MUJOCO_GL && export PYOPENGL_PLATFORM=$PYOPENGL_PLATFORM"
        if [ -n "${LIBERO_CONFIG_PATH:-}" ]; then
            worker_setup="$worker_setup && export LIBERO_CONFIG_PATH=$LIBERO_CONFIG_PATH"
        fi
        if [ -n "${WORKER_LD_LIBRARY_PATH:-}" ]; then
            worker_setup="$worker_setup && export LD_LIBRARY_PATH=$WORKER_LD_LIBRARY_PATH"
        fi

        # Keep the tmux command short: send-keys truncates long Hydra override lists.
        local worker_command="$worker_setup && \
            STATUS_FILE='$status_file' LOG_FILE='$log_file' RESULT_FILE='$result_file' && \
            CUDA_VISIBLE_DEVICES=$gpu_id $PYTHON_BIN experiments/libero/eval_libero_single.py \
            task=$CONFIG ckpt=$CKPT \
            EVALUATION.task_suite_name=$suite EVALUATION.task_id=$task_id gpu_id=$gpu_id \
            EVALUATION.num_trials=$NUM_TRIALS EVALUATION.output_dir=$OUTPUT_DIR $EXTRA_ARGS > \"\$LOG_FILE\" 2>&1; \
            rc=\$?; \
            if [ \$rc -eq 0 ] && [ -f \"\$RESULT_FILE\" ]; then \
                echo \"SUCCESS|$gpu_id|\$rc|\$(date +%s)|\$LOG_FILE\" > \"\$STATUS_FILE\"; \
            else \
                echo \"FAILED|$gpu_id|\$rc|\$(date +%s)|\$LOG_FILE\" > \"\$STATUS_FILE\"; \
            fi"
        printf '%s\n' "$worker_command" > "$worker_script"
        chmod 700 "$worker_script"

        # When the task exits, the worker script writes a status file for the scheduler.
        tmux select-pane -t $SESSION_NAME:$pane_info 2>/dev/null
        tmux send-keys -t $SESSION_NAME:$pane_info "clear" C-m 2>/dev/null
        tmux send-keys -t $SESSION_NAME:$pane_info "bash '$worker_script'" C-m 2>/dev/null
        return 0
    }

    launch_task() {
        local suite=$1
        local task_id=$2
        local gpu_id=$3
        local pane_info=$4

        record_task_gpu_mapping "$suite" "$task_id" "$gpu_id"
        local new_load=$(increment_gpu_load "$gpu_id")
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Assigned task: $suite task_id=$task_id -> GPU$gpu_id (load: $new_load/$MAX_TASKS_PER_GPU)"
        launch_task_on_pane "$suite" "$task_id" "$gpu_id" "$pane_info"
    }
    
    # Check completed tasks and clean up finished entries
    cleanup_completed_tasks() {
        CLEANED_COUNT=0
        NEW_FAILURE_COUNT=0
        NEW_RETRY_COUNT=0

        if [ ! -f "$TASK_GPU_MAP_FILE" ] || [ ! -s "$TASK_GPU_MAP_FILE" ]; then
            return 0
        fi

        local temp_map="$TASK_GPU_MAP_FILE.cleanup"
        > "$temp_map"

        while IFS=: read -r task_info gpu_id; do
            [ -z "$task_info" ] && continue
            local suite=$(echo "$task_info" | cut -d, -f1)
            local task_id=$(echo "$task_info" | cut -d, -f2)
            [ -z "$suite" ] || [ -z "$task_id" ] && continue

            local status_file="$TASK_STATUS_DIR/${suite}_task${task_id}.status"
            local any_result_pattern="$OUTPUT_DIR/$suite/gpu*_task${task_id}_results.json"
            local expected_log_file="$TASK_LOG_DIR/${suite}_task${task_id}_gpu${gpu_id}.log"

            # The result file exists: the task succeeded, so release the mapping and GPU load
            if task_result_exists "$suite" "$task_id"; then
                local new_load=$(decrement_gpu_load "$gpu_id")
                rm -f "$status_file"
                ((CLEANED_COUNT++))
                echo "[$(date '+%Y-%m-%d %H:%M:%S')] Task completed: $suite task_id=$task_id GPU$gpu_id released (load: $new_load/$MAX_TASKS_PER_GPU)"
                continue
            fi

            # The task process exited with failure: detect it, report it, and reclaim the mapping
            if [ -f "$status_file" ]; then
                IFS='|' read -r status status_gpu status_rc status_ts status_log < "$status_file"
                if [ "$status" = "FAILED" ]; then
                    local new_load=$(decrement_gpu_load "$gpu_id")
                    retry_or_fail_task "$suite" "$task_id" "$gpu_id" "${status_rc:-unknown}" "${status_log:-unknown}" "worker_exit"
                    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Task exited nonzero: $suite task_id=$task_id rc=$status_rc GPU$gpu_id (current load: $new_load/$MAX_TASKS_PER_GPU)"
                    rm -f "$status_file"
                    continue
                fi
                if [ "$status" = "SUCCESS" ]; then
                    local new_load=$(decrement_gpu_load "$gpu_id")
                    rm -f "$status_file"
                    ((CLEANED_COUNT++))
                    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Task completed (status file): $suite task_id=$task_id GPU$gpu_id released (load: $new_load/$MAX_TASKS_PER_GPU)"
                    continue
                fi
            fi

            if [ "$EVAL_STALE_SECONDS" -gt 0 ] && [ -f "$expected_log_file" ]; then
                local now_ts
                local log_mtime
                now_ts=$(date +%s)
                log_mtime=$(stat -c %Y "$expected_log_file" 2>/dev/null || echo "$now_ts")
                if [ $((now_ts - log_mtime)) -ge "$EVAL_STALE_SECONDS" ]; then
                    local new_load=$(decrement_gpu_load "$gpu_id")
                    retry_or_fail_task "$suite" "$task_id" "$gpu_id" "stale" "$expected_log_file" "stale_no_progress"
                    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Task stale: $suite task_id=$task_id GPU$gpu_id no log update for $((now_ts - log_mtime))s (current load: $new_load/$MAX_TASKS_PER_GPU)"
                    rm -f "$status_file"
                    continue
                fi
            fi

            # Still running: keep the mapping
            echo "$task_info:$gpu_id" >> "$temp_map"
        done < "$TASK_GPU_MAP_FILE"

        mv "$temp_map" "$TASK_GPU_MAP_FILE"
        return 0
    }

    
    # Main loop for dynamic task scheduling
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting dynamic task scheduling..."
    
    # Create the pending task queue
    PENDING_TASKS_FILE="$OUTPUT_DIR/pending_tasks.txt"
    > "$PENDING_TASKS_FILE"
    while IFS=, read -r suite task_id; do
        [ -z "$suite" ] && continue
        if [ "$RESUME_COMPLETED_RESULTS" = "1" ] && task_result_exists "$suite" "$task_id"; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Resume skip completed task: $suite task_id=$task_id"
            continue
        fi
        append_unique_pending_task "$suite" "$task_id"
    done < "$task_list_file"
    
    local total_tasks=$(wc -l < "$task_list_file")
    local monitoring_interval=${MONITORING_INTERVAL:-10}  # Monitoring interval in seconds
    local last_status_time=0
    local status_interval=${STATUS_INTERVAL:-30}  # Status display interval in seconds
    local max_launch_per_round=${MAX_LAUNCH_PER_ROUND:-$MAX_TASKS_PER_GPU}
    
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Total tasks: $total_tasks"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Max tasks per GPU: $MAX_TASKS_PER_GPU"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Available GPUs: ${GPU_ARRAY[*]}"
    
    # Initial launch phase: start initial tasks for each GPU
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting the initial launch phase..."
    local initial_launched=0
    local max_initial_tasks=$((NUM_GPUS * MAX_TASKS_PER_GPU))
    
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Planning to launch up to $max_initial_tasks initial tasks"
    
    # Simplified version: launch tasks in order and let find_least_loaded_gpu choose the GPU
    local task_array=()
    
    # Read all tasks into an array first
    while IFS=, read -r suite task_id; do
        [ -z "$suite" ] && continue
        task_array+=("$suite,$task_id")
    done < "$PENDING_TASKS_FILE"
    
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Loaded ${#task_array[@]} tasks"
    
    # Launch initial tasks
    for task_info in "${task_array[@]}"; do
        [ $initial_launched -ge $max_initial_tasks ] && break
        
        # Parse task info without using local
        suite=$(echo $task_info | cut -d, -f1)
        task_id=$(echo $task_info | cut -d, -f2)
        
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Processing task: suite=$suite, task_id=$task_id"
        
        # Find the least-loaded GPU
        gpu_id=$(find_least_loaded_gpu)
        if [ -z "$gpu_id" ]; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] All GPUs are fully loaded, stopping initial launch"
            break
        fi
        
        # Compute pane assignment directly in the parent process
        window_id=$((NEXT_PANE_INDEX / MAX_PANES))
        pane_id=$((NEXT_PANE_INDEX % MAX_PANES))
        pane_info="$window_id.$pane_id"
        
        # Ensure the window and pane exist
        ensure_pane_exists $window_id $pane_id
        
        # Increment the pane counter
        NEXT_PANE_INDEX=$((NEXT_PANE_INDEX + 1))
        
        # Launch the task
        launch_task "$suite" "$task_id" "$gpu_id" "$pane_info"
        
        ((initial_launched++))
        
        # Remove the task from the pending list
        grep -v "^$suite,$task_id$" "$PENDING_TASKS_FILE" > "$PENDING_TASKS_FILE.tmp" || true
        mv "$PENDING_TASKS_FILE.tmp" "$PENDING_TASKS_FILE"
        
        # Add a small delay to make sure the task starts cleanly
        sleep 0.5
    done
    
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Initial launch completed, started $initial_launched tasks"
    
    while true; do
        current_time=$(date +%s)

        # Clean up completed/failed tasks and synchronize GPU load
        cleanup_completed_tasks
        cleaned=$CLEANED_COUNT
        new_failures=$NEW_FAILURE_COUNT
        new_retries=$NEW_RETRY_COUNT
        total_failed=$(wc -l < "$FAILED_TASKS_FILE" 2>/dev/null || echo 0)

        if [ "$new_failures" -gt 0 ] && [ "$STOP_ON_TASK_FAILURE" = "1" ]; then
            echo "Detected failed subtasks, stopping the scheduler. Failure details: $FAILED_TASKS_FILE"
            cat "$FAILED_TASKS_FILE"
            return 2
        fi

        # Check whether all tasks have completed
        total_completed=$(find "$OUTPUT_DIR" -type f -name "gpu*_task*_results.json" | wc -l)
        if [ "$total_completed" -eq "$total_tasks" ]; then
            echo "All tasks are complete!"
            break
        fi

        # Try to launch new tasks
        launched_this_round=0

        # Read the pending task list.
        # Create a copy to avoid concurrent file access issues.
        temp_pending="$PENDING_TASKS_FILE.processing"
        cp "$PENDING_TASKS_FILE" "$temp_pending" 2>/dev/null || continue

        # Create a new pending task file
        > "$PENDING_TASKS_FILE"

        while IFS=, read -r suite task_id; do
            [ -z "$suite" ] && continue

            # Check whether the task is already complete
            result_file_pattern="$OUTPUT_DIR/$suite/gpu*_task${task_id}_results.json"
            if task_result_exists "$suite" "$task_id"; then
                continue
            fi

            # Check whether the task is already running.
            # The pending file should only keep tasks that are not running.
            running_gpu=$(get_task_gpu "$suite" "$task_id")
            if [ -n "$running_gpu" ]; then
                continue
            fi

            # Find the least-loaded GPU and try to launch
            gpu_id=$(find_least_loaded_gpu)
            if [ -n "$gpu_id" ]; then
                window_id=$((NEXT_PANE_INDEX / MAX_PANES))
                pane_id=$((NEXT_PANE_INDEX % MAX_PANES))
                pane_info="$window_id.$pane_id"

                ensure_pane_exists "$window_id" "$pane_id"
                NEXT_PANE_INDEX=$((NEXT_PANE_INDEX + 1))

                launch_task "$suite" "$task_id" "$gpu_id" "$pane_info"
                ((launched_this_round++))

                # Limit the number of launches per round to avoid overloading the system
                if [ $launched_this_round -ge $max_launch_per_round ]; then
                    while IFS=, read -r remaining_suite remaining_task_id; do
                        [ -n "$remaining_suite" ] && append_unique_pending_task "$remaining_suite" "$remaining_task_id"
                    done
                    break
                fi
            else
                # GPUs are fully loaded, put the task back into the pending queue
                append_unique_pending_task "$suite" "$task_id"
            fi
        done < "$temp_pending"

        # Clean up the temporary file
        rm -f "$temp_pending"

        running_count=$(wc -l < "$TASK_GPU_MAP_FILE" 2>/dev/null || echo 0)
        pending_count=$(wc -l < "$PENDING_TASKS_FILE" 2>/dev/null || echo 0)

        if [ "$running_count" -eq 0 ] && [ "$pending_count" -eq 0 ] && [ "$total_completed" -lt "$total_tasks" ]; then
            echo "Scheduling inconsistency: no running tasks and no pending tasks, but not all tasks are complete."
            echo "Completed: $total_completed/$total_tasks, failed: $total_failed"
            [ -s "$FAILED_TASKS_FILE" ] && cat "$FAILED_TASKS_FILE"
            return 2
        fi
        
        # Periodically display status
        if [ $((current_time - last_status_time)) -ge $status_interval ]; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Scheduling Status $(date '+%H:%M:%S') ==="
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Total tasks: $total_tasks"
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Completed: $total_completed"
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Remaining: $((total_tasks - total_completed))"
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running: $running_count"
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Pending: $pending_count"
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Failed: $total_failed"
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Launched this round: $launched_this_round"
            if [ "$cleaned" -gt 0 ] 2>/dev/null; then
                echo "[$(date '+%Y-%m-%d %H:%M:%S')] Cleaned this round: $cleaned"
            fi
            if [ "$new_retries" -gt 0 ] 2>/dev/null; then
                echo "[$(date '+%Y-%m-%d %H:%M:%S')] Retried this round: $new_retries"
            fi
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] === GPU Load Status ==="
            for gpu in "${GPU_ARRAY[@]}"; do
                load=$(get_gpu_load $gpu)
                percentage=$((load * 100 / MAX_TASKS_PER_GPU))
                echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU $gpu: $load/$MAX_TASKS_PER_GPU tasks ($percentage%)"
            done
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] =================="
            
            # Add detailed debug info to the status report
            show_debug_info
            echo ""
            last_status_time=$current_time
        fi
        
        # Wait before the next scheduling round
        sleep $monitoring_interval
    done
    
    # Clean up temporary files
    rm -f "$PENDING_TASKS_FILE" "$PENDING_TASKS_FILE.processing"

    # Check the final result
    echo "All tasks completed successfully!"
    # Run the result summarization script
    echo "Generating evaluation report..."
    "$PYTHON_BIN" experiments/libero/summarize_results.py --output_dir="$OUTPUT_DIR"
}


# Entrypoint
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    # Check whether a task file argument is provided
    if [ $# -lt 1 ]; then
        echo "Error: task file path is required"
        echo "Usage: $0 <task_file>"
        exit 1
    fi
    test_file="$1"
    run_libero_eval "$test_file"
    exit $?
fi
