# Fujian 33 farms (without 6, 32, 35, 36): wait for the fji* queues, rerun failed jobs once (the queue skips jobs whose log ends with DONE;
# first pass had CUDA OOM on the 16 GB node GPUs), then sync node results and summarize (prov_summary + cover_multi, CAR reference)
D=/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120; F=/shared_data_ssd3/liying/fujian_proto/output_drop4/proto/swode
L=$D/output/drop4_after.log
done1() { grep -q "ALL DONE" $D/output/queue_fji4090$1.log && ssh v1006001 "grep -q \"ALL DONE\" ~/wind_proto/output/queue_fji1$1.log" && ssh v1006002 "grep -q \"ALL DONE\" ~/wind_proto/output/queue_fji2$1.log"; }
until done1 ""; do sleep 300; done
echo "[$(date)] queues done (pass 1)" >> $L
grep " done " $D/output/queue_fji4090.log >> $L; for n in 1 2; do ssh v100600$n "grep \" done \" ~/wind_proto/output/queue_fji$n.log" >> $L; done
echo "pass 1 jobs done: $(grep -c ' done ' $L)  rc!=0: $(grep ' done ' $L | grep -vc 'rc=0')" >> $L
# pass 2: same queues again; finished jobs are skipped, failed ones rerun
cd $D/code; setsid nohup ../../../.runtime/chronos/bin/python gpu_queue.py fji4090 > $D/output/queue_fji4090_retry.log 2>&1 < /dev/null &
for n in 1 2; do timeout 60 ssh -n v100600$n "cd ~/wind_proto/code && (setsid nohup ~/anaconda3/envs/chronos/bin/python gpu_queue.py fji$n > ~/wind_proto/output/queue_fji${n}_retry.log 2>&1 < /dev/null &) ; exit 0"; done
sleep 60; until done1 "_retry"; do sleep 300; done
echo "[$(date)] queues done (pass 2, retry)" >> $L
grep " done " $D/output/queue_fji4090_retry.log >> $L; for n in 1 2; do ssh v100600$n "grep \" done \" ~/wind_proto/output/queue_fji${n}_retry.log" >> $L; done
echo "retry jobs: $(grep -c 'done' $D/output/queue_fji4090_retry.log) + nodes; rc!=0 in retry: $(cat $D/output/queue_fji4090_retry.log | grep ' done ' | grep -vc rc=0) (4090)" >> $L
for n in 1 2; do rsync -a v100600$n:wind_proto/output_fj_drop4/proto/swode/ $F/; done
echo "[$(date)] synced" >> $L
P=../../../.runtime/chronos/bin/python; mkdir -p $D/output_summary
for ss in main rand; do
  echo "=== FJ33 $ss prov_summary" >> $L; FJDROP=6,32,35,36 SUMDIR=$F REGION=FJ SEEDSET=$ss REF=J_SW_cdea_car_nt $P prov_summary.py >> $L 2>&1
  echo "=== FJ33 $ss cover_multi" >> $L; FJDROP=6,32,35,36 SUMDIR=$F REGION=FJ SEEDSET=$ss OMP_NUM_THREADS=8 $P cover_multi.py >> $L 2>&1
done
cp $F/prov_summary_FJ_*_33farms.json $F/cover_multi_FJ_*_33farms.json $D/output_summary/
echo "[$(date)] DROP4_FINISHED" >> $L
