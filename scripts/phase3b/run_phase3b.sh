#!/usr/bin/env bash
# FactRoute Phase 3B — Reproducible Sequential Experiment Orchestrator
#
# Guarantees (Section 9 & Section 12):
#   * set -euo pipefail (stops immediately on unexpected failure)
#   * Sequential execution by default (1 experiment per GPU)
#   * Pre-run GPU idle check inspecting BOTH memory (< 500 MiB) AND active
#     compute processes (never shares an occupied GPU, never kills any process)
#   * Flock-based duplicate-launch prevention
#   * Automatic skip-completed (run.done.json / eval.done.json) & auto-resume
#     from ckpt_latest if interrupted
#   * Individual per-run train & eval logs
#   * Persistent JSONL ledger recording Git SHA, config SHA-256, start/end
#     time, GPU-hours, peak VRAM, and exit code
#
# Usage:
#   bash scripts/phase3b/run_phase3b.sh --gpu 2 --stage B [--dry-run]
#   bash scripts/phase3b/run_phase3b.sh --gpu 2 --only b2_fact_qa,b2_ctx_fact_qa

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
STAGE="all"
ONLY=""
GPU_ID=""
DRY_RUN=0
SKIP_EVAL=0
MAX_VRAM_IDLE_MIB=500

usage() {
    cat <<EOF
Usage: bash scripts/phase3b/run_phase3b.sh --gpu <id> [options]

Options:
  --gpu <id>          Physical GPU index to use (verified idle before EVERY run)
  --stage <name>      Stage to run: A | A_h7 | B | C | D | all (default: all)
  --only <ids>        Comma-separated experiment names to run (overrides --stage)
  --skip-eval         Run training only (skip post-training validation eval)
  --dry-run           Print planned commands and GPU check without launching
  -h, --help          Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu) GPU_ID="$2"; shift 2 ;;
        --stage) STAGE="$2"; shift 2 ;;
        --only) ONLY="$2"; shift 2 ;;
        --skip-eval) SKIP_EVAL=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "[ERROR] Unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

if [[ -z "${GPU_ID}" ]]; then
    echo "[ERROR] --gpu <id> is required (explicit GPU pinning only)." >&2
    exit 2
fi

# Resolve outputs_root from configs/paths.yaml via FactRoute config loader
OUTPUTS_ROOT="$("${PYTHON_BIN}" -c '
from factroute.utils.config import load_config, resolve_paths, output_root
print(output_root(resolve_paths(load_config("configs/base.yaml"))))
')"

LOG_DIR="${OUTPUTS_ROOT}/phase3b/logs"
LOCK_DIR="${OUTPUTS_ROOT}/phase3b/locks"
LEDGER_FILE="${OUTPUTS_ROOT}/phase3b/run_ledger.jsonl"
mkdir -p "${LOG_DIR}" "${LOCK_DIR}"

# Keep caches and temporary files off root filesystem (/)
export TMPDIR="${TMPDIR:-$(dirname "${OUTPUTS_ROOT}")/tmp}"
export HF_HOME="${HF_HOME:-$(dirname "${OUTPUTS_ROOT}")/hf_cache}"
mkdir -p "${TMPDIR}" "${HF_HOME}"

# Prevent duplicate orchestrator runs on the same GPU
LOCK_FILE="${LOCK_DIR}/phase3b_gpu${GPU_ID}.lock"
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
    echo "[ERROR] Another Phase 3B orchestrator holds lock ${LOCK_FILE}. Aborting duplicate launch." >&2
    exit 1
fi

GIT_COMMIT="$(git rev-parse HEAD)"
GIT_DIRTY="$(git status --short | wc -l | tr -d ' ')"

check_gpu_idle() {
    local gid="$1"
    local line mem_mib uuid procs
    line="$(nvidia-smi --id="${gid}" --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)"
    uuid="$(echo "${line}" | awk -F',' '{gsub(/ /,"",$1); print $1}')"
    mem_mib="$(echo "${line}" | awk -F',' '{gsub(/ /,"",$2); print $2}')"
    procs="$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader | grep -F "${uuid}" || true)"

    if [[ -n "${procs}" ]]; then
        echo "[BLOCKED] GPU ${gid} (${uuid}) has active compute process(es):" >&2
        echo "${procs}" >&2
        echo "[BLOCKED] Refusing to share occupied GPU or kill external processes." >&2
        return 1
    fi
    if (( mem_mib >= MAX_VRAM_IDLE_MIB )); then
        echo "[BLOCKED] GPU ${gid} uses ${mem_mib} MiB (>= ${MAX_VRAM_IDLE_MIB} MiB threshold). Refusing to launch." >&2
        return 1
    fi
    echo "[gpu-check] GPU ${gid} CONFIRMED IDLE (${mem_mib} MiB used, 0 compute processes)."
    return 0
}

append_ledger() {
    local phase="$1" exp="$2" cfg="$3" cfg_sha="$4" start_iso="$5" end_iso="$6" wall_s="$7" peak_mb="$8" rc="$9"
    "${PYTHON_BIN}" - "$LEDGER_FILE" "$phase" "$exp" "$cfg" "$cfg_sha" "$GIT_COMMIT" "$GIT_DIRTY" \
        "$GPU_ID" "$start_iso" "$end_iso" "$wall_s" "$peak_mb" "$rc" <<'PY'
import json, sys
p, phase, exp, cfg, cfg_sha, git_c, git_d, gid, t0, t1, ws, pmb, rc = sys.argv[1:]
rec = {
    "phase": phase, "experiment": exp, "config": cfg, "config_sha256": cfg_sha,
    "git_commit": git_c, "git_dirty_files": int(git_d), "gpu_id": int(gid),
    "start_time": t0, "end_time": t1, "wall_seconds": float(ws),
    "gpu_hours": round(float(ws) / 3600.0, 5), "peak_gpu_mb": int(pmb),
    "exit_code": int(rc),
}
with open(p, "a") as f:
    f.write(json.dumps(rec) + "\n")
PY
}

# Format per entry: "exp_id|config_rel|seed|eval_components"
EXPERIMENTS=()
add_stage_A() {
    EXPERIMENTS+=(
        "b1_clean_seed1024|configs/phase3b/b1_clean_seed1024.yaml|1024|score,2x2,report_loss,generate,clinical"
        "b1_clean_seed42|configs/phase3b/b1_clean_seed42.yaml|42|score,2x2,report_loss,generate,clinical"
    )
}
add_stage_A_h7() {
    EXPERIMENTS+=(
        "b1_randomdrop_seed1024|configs/phase3b/b1_randomdrop_seed1024.yaml|1024|score,2x2,report_loss,generate,clinical"
        "b1_randomdrop_seed42|configs/phase3b/b1_randomdrop_seed42.yaml|42|score,2x2,report_loss,generate,clinical"
    )
}
add_stage_B() {
    EXPERIMENTS+=(
        "b1_extended|configs/phase3b/b1_extended.yaml|2026|score,2x2,report_loss,generate,clinical"
        "b2_fact_qa|configs/phase3b/b2_fact_qa.yaml|2026|score,2x2,report_loss,generate,clinical"
        "b2_ctx_fact_qa|configs/phase3b/b2_ctx_fact_qa.yaml|2026|score,2x2,report_loss,generate,clinical"
    )
}
add_stage_C() {
    EXPERIMENTS+=(
        "visual_probe_linear|configs/phase3b/visual_probe_linear.yaml|2026|visual"
        "visual_probe_mlp|configs/phase3b/visual_probe_mlp.yaml|2026|visual"
        "visual_probe_concept_query|configs/phase3b/visual_probe_concept_query.yaml|2026|visual"
        "visual_lora_concept_query|configs/phase3b/visual_lora_concept_query.yaml|2026|visual"
    )
}
add_stage_D() {
    EXPERIMENTS+=(
        "factorial_baseline|configs/phase3b/factorial_baseline.yaml|2026|score,2x2,report_loss,generate,clinical"
        "factorial_visual|configs/phase3b/factorial_visual.yaml|2026|visual,score,2x2,report_loss,generate,clinical"
        "factorial_context|configs/phase3b/factorial_context.yaml|2026|score,2x2,report_loss,generate,clinical"
        "factorial_full|configs/phase3b/factorial_full.yaml|2026|visual,score,2x2,report_loss,generate,clinical"
    )
}

case "${STAGE}" in
    A) add_stage_A ;;
    A_h7) add_stage_A; add_stage_A_h7 ;;
    B) add_stage_B ;;
    C) add_stage_C ;;
    D) add_stage_D ;;
    all) add_stage_A; add_stage_B; add_stage_C; add_stage_D ;;
    *) echo "[ERROR] Unknown --stage ${STAGE}" >&2; exit 2 ;;
esac

# Optional filter via --only
if [[ -n "${ONLY}" ]]; then
    ALL_EXPS=()
    add_stage_A; add_stage_A_h7; add_stage_B; add_stage_C; add_stage_D
    ALL_EXPS=("${EXPERIMENTS[@]}")
    EXPERIMENTS=()
    IFS=',' read -ra WANT <<< "${ONLY}"
    for w in "${WANT[@]}"; do
        found=0
        for row in "${ALL_EXPS[@]}"; do
            eid="${row%%|*}"
            if [[ "${eid}" == "${w}" ]]; then
                EXPERIMENTS+=("${row}")
                found=1
                break
            fi
        done
        if [[ "${found}" -eq 0 ]]; then
            echo "[ERROR] Unknown experiment in --only: ${w}" >&2
            exit 2
        fi
    done
fi

echo "=== FactRoute Phase 3B Orchestrator ==="
echo "Git commit : ${GIT_COMMIT} (dirty files: ${GIT_DIRTY})"
echo "GPU pinned : ${GPU_ID}"
echo "Outputs    : ${OUTPUTS_ROOT}/phase3b"
echo "Experiments: ${#EXPERIMENTS[@]}"

for row in "${EXPERIMENTS[@]}"; do
    IFS='|' read -r EXP_ID CFG_REL SEED EVAL_COMPS <<< "${row}"
    CFG_SHA="$(sha256sum "${CFG_REL}" | awk '{print $1}')"
    EXP_NAME="$("${PYTHON_BIN}" -c "from factroute.utils.config import load_config; c=load_config('${CFG_REL}'); print(c.get('experiment_name') or c.get('method'))")"
    RUN_DIR="${OUTPUTS_ROOT}/phase3b/runs/${EXP_NAME}/seed${SEED}"
    EVAL_LABEL="${EXP_ID}_seed${SEED}"
    EVAL_DIR="${OUTPUTS_ROOT}/phase3b/eval/${EVAL_LABEL}"
    TRAIN_LOG="${LOG_DIR}/${EXP_ID}_seed${SEED}_train.log"
    EVAL_LOG="${LOG_DIR}/${EXP_ID}_seed${SEED}_eval.log"

    # ---------------------- TRAIN ----------------------
    if [[ -f "${RUN_DIR}/run.done.json" ]]; then
        echo "[skip] TRAIN already completed: ${EXP_ID} (${RUN_DIR}/run.done.json)"
    else
        RESUME_ARGS=()
        if [[ -d "${RUN_DIR}/ckpt_latest" ]]; then
            echo "[resume] Found interrupted checkpoint ${RUN_DIR}/ckpt_latest"
            RESUME_ARGS=(--resume "${RUN_DIR}/ckpt_latest")
        fi
        if [[ "${DRY_RUN}" -eq 1 ]]; then
            echo "[dry-run] TRAIN ${EXP_ID}: ${PYTHON_BIN} -u scripts/phase3b/train_phase3b.py -c ${CFG_REL} --seed ${SEED} -g ${GPU_ID} ${RESUME_ARGS[*]:-}"
        else
            check_gpu_idle "${GPU_ID}"
            T0_ISO="$(date -Iseconds)"
            T0_S="$(date +%s)"
            set +e
            "${PYTHON_BIN}" -u scripts/phase3b/train_phase3b.py \
                -c "${CFG_REL}" --seed "${SEED}" -g "${GPU_ID}" "${RESUME_ARGS[@]}" \
                2>&1 | tee -a "${TRAIN_LOG}"
            RC=${PIPESTATUS[0]}
            set -e
            T1_ISO="$(date -Iseconds)"
            T1_S="$(date +%s)"
            WALL_S=$((T1_S - T0_S))
            PEAK_MB=0
            if [[ -f "${RUN_DIR}/training_summary.json" ]]; then
                PEAK_MB="$("${PYTHON_BIN}" -c "import json; print(int(json.load(open('${RUN_DIR}/training_summary.json')).get('peak_gpu_mb', 0)))")"
            fi
            append_ledger "train" "${EXP_ID}" "${CFG_REL}" "${CFG_SHA}" "${T0_ISO}" "${T1_ISO}" "${WALL_S}" "${PEAK_MB}" "${RC}"
            if [[ "${RC}" -ne 0 ]]; then
                echo "[FATAL] TRAIN ${EXP_ID} failed with exit code ${RC}. Stopping orchestrator." >&2
                exit "${RC}"
            fi
        fi
    fi

    # ---------------------- EVAL -----------------------
    if [[ "${SKIP_EVAL}" -eq 1 ]]; then
        continue
    fi
    if [[ -f "${EVAL_DIR}/eval.done.json" ]]; then
        echo "[skip] EVAL already completed: ${EVAL_LABEL} (${EVAL_DIR}/eval.done.json)"
    else
        CKPT_FINAL="${RUN_DIR}/ckpt_final"
        if [[ "${DRY_RUN}" -eq 1 ]]; then
            echo "[dry-run] EVAL  ${EVAL_LABEL}: ${PYTHON_BIN} -u scripts/phase3b/eval_phase3b.py --label ${EVAL_LABEL} --ckpt ${CKPT_FINAL} --components ${EVAL_COMPS} -g ${GPU_ID}"
        else
            check_gpu_idle "${GPU_ID}"
            T0_ISO="$(date -Iseconds)"
            T0_S="$(date +%s)"
            set +e
            "${PYTHON_BIN}" -u scripts/phase3b/eval_phase3b.py \
                --label "${EVAL_LABEL}" --ckpt "${CKPT_FINAL}" \
                --components "${EVAL_COMPS}" -g "${GPU_ID}" \
                2>&1 | tee -a "${EVAL_LOG}"
            RC=${PIPESTATUS[0]}
            set -e
            T1_ISO="$(date -Iseconds)"
            T1_S="$(date +%s)"
            WALL_S=$((T1_S - T0_S))
            PEAK_MB=0
            if [[ -f "${EVAL_DIR}/summary.json" ]]; then
                PEAK_MB="$("${PYTHON_BIN}" -c "import json; print(int(json.load(open('${EVAL_DIR}/summary.json')).get('timing', {}).get('peak_gpu_mb', 0)))")"
            fi
            append_ledger "eval" "${EXP_ID}" "${CFG_REL}" "${CFG_SHA}" "${T0_ISO}" "${T1_ISO}" "${WALL_S}" "${PEAK_MB}" "${RC}"
            if [[ "${RC}" -ne 0 ]]; then
                echo "[FATAL] EVAL ${EVAL_LABEL} failed with exit code ${RC}. Stopping orchestrator." >&2
                exit "${RC}"
            fi
        fi
    fi
done

echo "=== Phase 3B orchestrator finished cleanly ==="
