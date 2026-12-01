#!/bin/bash
# On v1006002: wait for the training process of model $1 (proto_models_v2.py) to end, then run eval-only on GPU $2.
cd ~/wind_proto/code
n=$1; g=$2
pid=$(ps -eo pid,args | grep "proto_models_v2.py $n\$" | grep -v grep | awk '{print $1}')
while [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; do sleep 20; done
if [ -f ../output/proto/$n.pt ] && [ ! -f ../output/proto/result_$n.json ]; then
  CUDA_VISIBLE_DEVICES=$g PROTO_OUT=$HOME/wind_proto/output TORCH_THREADS=8 \
    ~/anaconda3/envs/chronos/bin/python proto_models_v3.py $n eval > ../output/proto/log_${n}_eval.txt 2>&1
fi
