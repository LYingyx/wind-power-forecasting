# Fujian without farms 6, 32, 35, 36 (33 farms): wait for the fji* queues, sync node results, summaries (prov_summary + cover_multi) with the CAR model as reference
D=/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120; F=/shared_data_ssd3/liying/fujian_proto/output_drop4/proto/swode
L=$D/output/drop4_after.log
until grep -q "ALL DONE" $D/output/queue_fji4090.log && ssh v1006001 "grep -q \"ALL DONE\" ~/wind_proto/output/queue_fji1.log" && ssh v1006002 "grep -q \"ALL DONE\" ~/wind_proto/output/queue_fji2.log"; do sleep 300; done
echo "[$(date)] queues done" >> $L
grep " done " $D/output/queue_fji4090.log >> $L; for n in 1 2; do ssh v100600$n "grep \" done \" ~/wind_proto/output/queue_fji$n.log" >> $L; done
echo "jobs done: $(grep -c ' done ' $L)  rc!=0: $(grep ' done ' $L | grep -vc 'rc=0')" >> $L
for n in 1 2; do rsync -a v100600$n:wind_proto/output_fj_drop4/proto/swode/ $F/; done
echo "[$(date)] synced" >> $L
cd $D/code; P=../../../.runtime/chronos/bin/python; mkdir -p $D/output_summary
for ss in main rand; do
  echo "=== FJ33 $ss prov_summary" >> $L; FJDROP=6,32,35,36 SUMDIR=$F REGION=FJ SEEDSET=$ss REF=J_SW_cdea_car_nt $P prov_summary.py >> $L 2>&1
  echo "=== FJ33 $ss cover_multi" >> $L; FJDROP=6,32,35,36 SUMDIR=$F REGION=FJ SEEDSET=$ss OMP_NUM_THREADS=8 $P cover_multi.py >> $L 2>&1
done
cp $F/prov_summary_FJ_*_33farms.json $F/cover_multi_FJ_*_33farms.json $D/output_summary/
echo "[$(date)] DROP4_FINISHED" >> $L
