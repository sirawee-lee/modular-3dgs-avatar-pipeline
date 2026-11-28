#!/bin/bash
# Convenience wrapper for the command we've been using to test timing/benchmarking:
# audio-file input -> live GStreamer stream only (no PNGs/.ply/mp4 saved to disk).
#
# Usage:
#   scripts/run_experiment.sh [audio_file] [extra run_text2hugs.py args...]
#
# Examples:
#   scripts/run_experiment.sh                              # uses the default sample clip below
#   scripts/run_experiment.sh audio_inputs/2run.mp3
#   scripts/run_experiment.sh audio_inputs/4dance.mp3 --scene citron
#   scripts/run_experiment.sh --prompt "a person jumps"    # text prompt instead of audio (first arg
#                                                           # starting with -- is treated as an extra arg)
#
# Afterward, check in the printed run directory:
#   benchmark_timing.csv       - per-stage timing (5 rows)
#   hugs_logs/frame_timing.csv - per-frame timing (one row per rendered frame)

set -e
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

./scripts/start_streaming.sh

AUDIO_FILE="audio_inputs/8wave.mp3"
if [[ -n "$1" && "$1" != --* ]]; then
    AUDIO_FILE="$1"
    shift
fi

echo ""
echo "[run_experiment] audio file: $AUDIO_FILE"
echo "[run_experiment] open http://127.0.0.1:9080/hugs_stream in a browser to watch live"
echo ""

/home/sigma/anaconda3/envs/hugs/bin/python scripts/run_text2hugs.py \
    --audio-file "$AUDIO_FILE" \
    --out_root ./output_text2hugs \
    --scene bike --center --tz 1.0 \
    --stream-live --stream-only \
    "$@"
