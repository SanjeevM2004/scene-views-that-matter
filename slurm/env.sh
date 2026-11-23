# Shared settings for the Slurm jobs. Fill in the TODOs once the environment exists.
export ACCOUNT=csci_ga_2271-2026fa
export NETID=${NETID:?set NETID, e.g. export NETID=ab1234}
export REPO=/scratch/$NETID/scene-views-that-matter
export DATA=/scratch/$NETID/arkitscenes            # raw ARKitScenes download
export HF_HOME=/scratch/$NETID/hf_cache            # DINOv2 weights cache
export SIF=${SIF:-/share/apps/images/TODO.sif}     # TODO: Singularity OS image
export OVERLAY=${OVERLAY:-/scratch/$NETID/mvfp_overlay.ext3}   # TODO: conda overlay

# Run a command inside the container with the conda env activated.
run() {
  singularity exec --nv --overlay "$OVERLAY":ro "$SIF" \
    /bin/bash -c "source /ext3/env.sh; cd $REPO; $*"
}
