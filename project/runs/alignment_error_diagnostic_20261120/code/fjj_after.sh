# constant-diffusion ablation J_SW_cdea_car_cs on the second (random) seed set: JL, FJ 37 farms, FJ 33 farms (without 6, 32, 35, 36)
# wait for fjj4090 / fjj1, rerun failed jobs once (finished jobs are skipped), sync, rand-set summaries with the CAR model as reference
D=/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120
F37=/shared_data_ssd3/liying/fujian_proto/output/proto/swode; F33=/shared_data_ssd3/liying/fujian_proto/output_drop4/proto/swode
L=$D/output/fjj_after.log; P=../../../.runtime/chronos/bin/python; cd $D/code
qd() { grep -q "ALL DONE" $D/output/queue_fjj4090$1.log && ssh v1006001 "grep -q \"ALL DONE\" ~/wind_proto/output/queue_fjj1$1.log"; }
until qd ""; do sleep 300; done
echo "[$(date)] pass 1 done" >> $L; grep " done " $D/output/queue_fjj4090.log >> $L; ssh v1006001 "grep \" done \" ~/wind_proto/output/queue_fjj1.log" >> $L
if grep " done " $L | grep -vq "rc=0"; then
  setsid nohup $P gpu_queue.py fjj4090 > $D/output/queue_fjj4090_retry.log 2>&1 < /dev/null &
  timeout 60 ssh -n v1006001 "cd ~/wind_proto/code && (setsid nohup ~/anaconda3/envs/chronos/bin/python gpu_queue.py fjj1 > ~/wind_proto/output/queue_fjj1_retry.log 2>&1 < /dev/null &) ; exit 0"
  sleep 60; until qd "_retry"; do sleep 300; done
  echo "[$(date)] retry done" >> $L; grep " done " $D/output/queue_fjj4090_retry.log >> $L; ssh v1006001 "grep \" done \" ~/wind_proto/output/queue_fjj1_retry.log" >> $L
fi
rsync -a --include="*car_cs*" --exclude="*" v1006001:wind_proto/output_fj/proto/swode/ $F37/
rsync -a v1006001:wind_proto/output_fj_drop4/proto/swode/ $F33/
echo "[$(date)] synced" >> $L
echo "=== JL rand" >> $L; REGION=JL SEEDSET=rand REF=J_SW_cdea_car_nt $P prov_summary.py >> $L 2>&1
echo "=== FJ37 rand" >> $L; REGION=FJ SEEDSET=rand REF=J_SW_cdea_car_nt $P prov_summary.py >> $L 2>&1
echo "=== FJ33 rand" >> $L; FJDROP=6,32,35,36 SUMDIR=$F33 REGION=FJ SEEDSET=rand REF=J_SW_cdea_car_nt $P prov_summary.py >> $L 2>&1
cp $D/output/proto/swode/prov_summary_JL_rand_ref_J_SW_cdea_car_nt.json $F37/prov_summary_FJ_rand_ref_J_SW_cdea_car_nt.json $F33/prov_summary_FJ_rand_ref_J_SW_cdea_car_nt_33farms.json $D/output_summary/
echo "[$(date)] FJJ_FINISHED" >> $L
