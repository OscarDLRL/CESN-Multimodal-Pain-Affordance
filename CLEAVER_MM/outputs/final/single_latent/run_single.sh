#!/bin/bash
# Single shared-latent CESN (experiments/single_latent.py) on the original DMBN-style AE and on AEs trained
# with the z_v = z_p alignment loss (weights 0.1, 1.0). Seed 42. The reported model is untouched.
cd /home/oscar/Projects/CESN_Multimodal_Pain_Affordance
export CLEAVER_MM_TASK=dense
PY=/home/oscar/miniconda3/envs/esn/bin/python
L=CLEAVER_MM/outputs/final/single_latent
for W in 0.1 1.0; do
  R=shared_dense_a$W
  if [ ! -f CLEAVER_MM/outputs/autoencoder/$R/autoencoder.pt ]; then
    $PY -m CLEAVER_MM.autoencoder.shared train --run $R --w-align $W > $L/train_$R.log 2>&1 || { echo "FAIL train $R"; continue; }
  fi
  $PY -m CLEAVER_MM.autoencoder.shared export --run $R > $L/export_$R.log 2>&1 || { echo "FAIL export $R"; continue; }
  $PY -m CLEAVER_MM.autoencoder.shared joints --run $R > $L/joints_$R.log 2>&1 || echo "FAIL joints $R"
done
for R in shared_dense shared_dense_a0.1 shared_dense_a1.0; do
  $PY -m CLEAVER_MM.experiments.single_latent $R selection detector evaluation extras > $L/single_$R.log 2>&1 || echo "FAIL single $R"
  echo "DONE $R"
done
echo SINGLE_ALL_DONE
