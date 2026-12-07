#!/bin/bash
# One array task per structure; every mode of a structure runs on the same node.
#
#   N=$(python benchmarks/xray_modes.py count manifest.tsv)
#   sbatch -p <partition> --array=0-$((N-1))%32 benchmarks/xray_modes.sbatch manifest.tsv results
#
# The partition is site-specific: pick it from `sinfo -s`. Extra arguments after the
# results directory go to `xray_modes.py run` (e.g. `--repeats 1,2` for the noise subset).
# Run from the repository root with the project environment active.
#SBATCH --job-name=xray-modes
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-xray-modes-%A_%a.out

set -euo pipefail

# torch's OpenMP workers otherwise spin after every parallel op and contend with the
# kernels' rayon pool; the console scripts set this, a bare `python` does not.
export OMP_WAIT_POLICY=PASSIVE

manifest=$1
results=$2
shift 2
python benchmarks/xray_modes.py run "$manifest" "$results" \
    --task "$SLURM_ARRAY_TASK_ID" "$@"
