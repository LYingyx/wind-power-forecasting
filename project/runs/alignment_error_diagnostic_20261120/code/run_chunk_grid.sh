#!/bin/bash
# On v1006002: block-autoregression x dropout-rate grid, several processes per GPU.
cd ~/wind_proto/code
run() {  # name gpu
  CUDA_VISIBLE_DEVICES=$2 PROTO_OUT=$HOME/wind_proto/output TORCH_THREADS=4 OMP_NUM_THREADS=4 \
    nohup setsid ~/anaconda3/envs/chronos/bin/python proto_models_v4.py $1 > ../output/proto/log_$1.txt 2>&1 < /dev/null &
}
run DAR_c1_p0.1 3; run DAR_c4_p0.1 3; run DAR_c12_p0.1 3
run DAR_c1_p0.2 1; run DAR_c4_p0.2 1; run DAR_c12_p0.2 1
run DAR_c1_p0.3 2; run DAR_c4_p0.3 2
run DAR_c12_p0.3 0
sleep 2; ps -eo pid,args | grep proto_models_v4 | grep -v grep | wc -l
