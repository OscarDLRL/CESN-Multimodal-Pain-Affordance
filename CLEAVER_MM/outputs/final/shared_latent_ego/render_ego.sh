#!/bin/bash
# Finish the egocentric observed-agent sets: opposite/interp (resume) and left (dense + interp).
# 4 shards in parallel (the crashed run used 8 alongside AE training). maniskill-data env with a clean
# environment (the activated conda base breaks the NVIDIA Vulkan ICD).
cd /home/oscar/Projects/CESN_Multimodal_Pain_Affordance
PY=/home/oscar/miniconda3/envs/maniskill-data/bin/python
render() {  # agent src nshards
  local A=$1 S=$2 N=$3 O=datasets/ego/$1
  mkdir -p $O
  for i in $(seq 0 $((N-1))); do
    env -i HOME=$HOME PATH=/usr/bin:/bin $PY -m Data_makers.build_mirror_agent --src $S --shard $i $N --agent $A --camera ego --out $O > $O/log_${S}_$i.txt 2>&1 &
  done
  wait
  env -i HOME=$HOME PATH=/usr/bin:/bin $PY -m Data_makers.build_mirror_agent --src $S --merge --agent $A --camera ego --out $O || { echo "FAIL merge $A $S"; exit 1; }
}
# render opposite interp 8   # done (108 merged)
render left dense 4
render left interp 4
echo RENDER_ALL_DONE
