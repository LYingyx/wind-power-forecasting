#!/bin/bash
# Fujian: wait for the Pangu crop, build dataset2 / masks / rolling data with the Jilin scripts (REGION=FJ), smoke-test the joint
# model, copy the data to both nodes and start the fja queues on all three machines.
set -e
D=/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120; PY=$D/../../.runtime/chronos/bin/python
FO=/shared_data_ssd3/liying/fujian_proto/output; LOG=$D/output/fj_pipeline.log
until [ -f /shared_data_ssd3/liying/fujian_pangu_daily_20261127/READY.json ]; do sleep 60; done
cd $D/code; export REGION=FJ PROTO_OUT=$FO
echo "[$(date)] crop ready: $(cat /shared_data_ssd3/liying/fujian_pangu_daily_20261127/READY.json | tr -d '\n' | cut -c1-200)" >> $LOG
$PY proto_data2.py >> $LOG 2>&1; echo "[$(date)] dataset2 done" >> $LOG
$PY data_quality2.py >> $LOG 2>&1; echo "[$(date)] masks done" >> $LOG
ROLL_FARMS=ALL ROLL_OUT=rolldata_J53.npz $PY roll_data.py >> $LOG 2>&1; echo "[$(date)] rolling data done" >> $LOG
ln -sf rolldata_J53.npz $FO/proto/rolldata.npz   # swode2.py (imported for the model classes) reads farm 0 from rolldata.npz
G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)
CUDA_VISIBLE_DEVICES=$G JSMOKE=1 JESI=1 JNT=1 SEED=0 RTAG=_sm ROLL=1 TORCH_THREADS=3 $PY swode_joint.py J53 J_SW_cdeaU,J_HET,J_TS_TCN > $D/output/fj_smoke.log 2>&1 || true
grep -q '^DONE' $D/output/fj_smoke.log || { echo "[$(date)] SMOKE FAILED" >> $LOG; exit 1; }
echo "[$(date)] smoke ok: $(grep -c RESULT $D/output/fj_smoke.log) results" >> $LOG
rm -f $FO/proto/swode/result_f*_s0_roll_esw*_sm* 2>/dev/null || true
for n in 1 2; do
  ssh v100600$n "mkdir -p ~/wind_proto/output_fj/proto"
  rsync -a $FO/proto/dataset2.npz $FO/proto/sample_masks2.npz $FO/proto/rolldata_J53.npz $FO/proto/rolldata.npz v100600$n:wind_proto/output_fj/proto/
  scp -q swode_joint.py swode2.py det_joint.py ts_baselines.py baselines_joint.py usde.py gpu_queue.py redo_fja$n.txt v100600$n:~/wind_proto/code/
  ssh -f v100600$n "cd ~/wind_proto/code && setsid nohup ~/anaconda3/envs/chronos/bin/python gpu_queue.py fja$n > ~/wind_proto/output/proto/swode/queue_fja$n.log 2>&1 < /dev/null &"
done
setsid nohup $PY gpu_queue.py fja4090 > $D/output/proto/swode/queue_fja4090.log 2>&1 < /dev/null &
echo "[$(date)] queues launched" >> $LOG
