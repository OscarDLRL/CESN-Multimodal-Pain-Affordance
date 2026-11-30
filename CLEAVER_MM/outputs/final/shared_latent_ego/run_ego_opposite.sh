#!/bin/bash
# DMBN-faithful study (egocentric camera, other Panda OPPOSITE only: left is out of reach at y=0.615), 3 seeds.
cd /home/oscar/Projects/CESN_Multimodal_Pain_Affordance
export CLEAVER_MM_TASK=dense_ego
PY=/home/oscar/miniconda3/envs/esn/bin/python
L=CLEAVER_MM/outputs/final/shared_latent_ego
LOCK=$L/gpu_train.lock
E=datasets/ego
extract() {  # image-only AE: latents of own and observed-agent sets
  local R=$1
  $PY -m CLEAVER_MM.autoencoder.extract_latents --run $R --dataset $E/self/dense.h5 --name latents.h5 &&
  $PY -m CLEAVER_MM.autoencoder.extract_latents --run $R --dataset $E/self/interp.h5 --name latents_interp.h5 &&
  for t in opposite; do for p in dense interp; do
    $PY -m CLEAVER_MM.autoencoder.extract_latents --run $R --dataset $E/$t/$p.h5 --name latents_mirror_${t}_$p.h5 || return 1
  done; done
}
cesn() {  # unchanged CESN study + both mirror cases
  local R=$1
  $PY -m CLEAVER_MM.experiments.shared_pipeline $R selection detector evaluation &&
  CLEAVER_MM_MIRROR=opposite $PY -m CLEAVER_MM.experiments.shared_pipeline $R mirror

}
lane() {
  local s=$1 IMG SH
  if [ $s = 42 ]; then IMG=v6_dense_ego; SH=shared_dense_ego; else IMG=v6_dense_ego_s$s; SH=shared_dense_ego_s$s; fi
  flock $LOCK env CLEAVER_MM_SEED=$s $PY -m CLEAVER_MM.autoencoder.train --run $IMG > $L/train_$IMG.log 2>&1 || { echo "FAIL train $IMG"; return; }
  extract $IMG > $L/extract_$IMG.log 2>&1 || { echo "FAIL extract $IMG"; return; }
  flock $LOCK $PY -m CLEAVER_MM.autoencoder.shared train --run $SH --base $IMG --seed $s > $L/train_$SH.log 2>&1 || { echo "FAIL train $SH"; return; }
  $PY -m CLEAVER_MM.autoencoder.shared export --run $SH > $L/export_$SH.log 2>&1 || { echo "FAIL export $SH"; return; }
  $PY -m CLEAVER_MM.autoencoder.shared joints --run $SH > $L/joints_$SH.log 2>&1 || echo "FAIL joints $SH"
  cesn $IMG > $L/cesn_$IMG.log 2>&1 || echo "FAIL cesn $IMG"
  cesn $SH > $L/cesn_$SH.log 2>&1 || echo "FAIL cesn $SH"
  echo "LANE $s DONE"
}
while pgrep -f "single_latent|autoencoder.shared" >/dev/null; do sleep 60; done  # wait for the single-latent run (GPU)
lane 42 & sleep 30; lane 1 & sleep 30; lane 2 &
wait
echo EGO_ALL_DONE
