#!/bin/bash
# =============================================================================
# W&B Sweep Runner - Simple 2 GPU Setup
# =============================================================================
#
# USAGE:
#   Step 1: Create sweep (run once)
#       cd /home/iit-dharwad/Underwater/research_model
#       wandb sweep --project underwater-loss-opt configs/sweep_config.yaml
#       # This prints: wandb agent <entity>/underwater-loss-opt/<sweep_id>
#
#   Step 2: Run this script with the FULL sweep path
#       ./run_sweep.sh <entity>/underwater-loss-opt/<sweep_id>
#
#   OR run agents manually in 2 terminals:
#       Terminal 1: CUDA_VISIBLE_DEVICES=0 wandb agent <sweep_path>
#       Terminal 2: CUDA_VISIBLE_DEVICES=1 wandb agent <sweep_path>
#
# =============================================================================

set -e

SWEEP_PATH=$1

if [ -z "$SWEEP_PATH" ]; then
    echo "=========================================="
    echo "  W&B Sweep Runner for 2 GPUs"
    echo "=========================================="
    echo ""
    echo "STEP 1 - Create sweep (if not done):"
    echo "  wandb sweep --project underwater-loss-opt configs/sweep_config.yaml"
    echo ""
    echo "STEP 2 - Run with the full sweep path printed above:"
    echo "  ./run_sweep.sh <entity>/underwater-loss-opt/<sweep_id>"
    echo ""
    echo "Example:"
    echo "  ./run_sweep.sh myname/underwater-loss-opt/abc123xy"
    echo ""
    exit 1
fi

# Activate conda environment
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate diff

cd "$(dirname "$0")"

echo "=========================================="
echo "Starting 2 W&B agents on GPUs 0 and 1"
echo "Sweep: $SWEEP_PATH"
echo "=========================================="

# Cleanup function
cleanup() {
    echo ""
    echo "Stopping agents..."
    kill $PID0 $PID1 2>/dev/null || true
    exit 0
}
trap cleanup SIGINT SIGTERM

# Start agent on GPU 0
echo "Starting agent on GPU 0..."
CUDA_VISIBLE_DEVICES=0 wandb agent $SWEEP_PATH &
PID0=$!

sleep 3

# Start agent on GPU 1
echo "Starting agent on GPU 1..."
CUDA_VISIBLE_DEVICES=1 wandb agent $SWEEP_PATH &
PID1=$!

echo ""
echo "Both agents running!"
echo "Monitor at: https://wandb.ai"
echo "Press Ctrl+C to stop"
echo ""

wait $PID0 $PID1
