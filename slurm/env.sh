# Shared settings for the HPC scripts. Source from the repo root.
export ACCOUNT=csci_ga_2271-2026fa
export NETID=${NETID:-$(whoami)}
export BASE=/scratch/$NETID
export REPO=${REPO:-$BASE/scene-views-that-matter}
export DATA=${DATA:-$BASE/arkitscenes}             # raw ARKitScenes download ($DATA/3dod/...)
export HF_HOME=${HF_HOME:-$BASE/hf_cache}          # DINOv2 weights cache
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$BASE/pip_cache}
export VENV=${VENV:-$BASE/venvs/mvfp}              # default: plain Python venv on scratch
export SIF=${SIF:-}                                # optional: Singularity image + overlay instead
export OVERLAY=${OVERLAY:-}

# Run a command from the repo root inside the configured environment.
run() {
  if [ -n "$SIF" ] && [ -f "$SIF" ]; then
    singularity exec --nv --overlay "$OVERLAY":ro "$SIF" \
      /bin/bash -c "source /ext3/env.sh; cd $REPO; $*"
  else
    /bin/bash -c "source $VENV/bin/activate; cd $REPO; $*"
  fi
}
