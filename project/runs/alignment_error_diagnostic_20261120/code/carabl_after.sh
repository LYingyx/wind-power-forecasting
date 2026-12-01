# wait for the CAR ablation / second-seed queues (fjh*), sync results to 4090, per-province summaries with the CAR model as reference
D=/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120; R=$D/output/proto/swode
F=/shared_data_ssd3/liying/fujian_proto/output/proto/swode; L=$D/output/carabl_after.log
until grep -q "ALL DONE" $D/output/queue_fjh4090.log && ssh v1006001 "grep -q \"ALL DONE\" ~/wind_proto/output/queue_fjh1.log" && ssh v1006002 "grep -q \"ALL DONE\" ~/wind_proto/output/queue_fjh2.log"; do sleep 300; done
echo "[$(date)] queues done" >> $L
grep " done " $D/output/queue_fjh4090.log >> $L; for n in 1 2; do ssh v100600$n "grep \" done \" ~/wind_proto/output/queue_fjh$n.log" >> $L; done
for n in 1 2; do
  rsync -a --include="*car*" --exclude="*" v100600$n:wind_proto/output_fj/proto/swode/ $F/
  rsync -a --include="*car*" --exclude="*" v100600$n:wind_proto/output/proto/swode/ $R/
done
echo "[$(date)] synced" >> $L
cd $D/code; P=../../../.runtime/chronos/bin/python; mkdir -p $D/output_summary
for r in JL FJ; do for ss in main rand; do
  echo "=== $r $ss" >> $L; REGION=$r SEEDSET=$ss REF=J_SW_cdea_car_nt $P prov_summary.py >> $L 2>&1
done; done
cp $R/prov_summary_JL_*_ref_J_SW_cdea_car_nt.json $F/prov_summary_FJ_*_ref_J_SW_cdea_car_nt.json $D/output_summary/
echo "[$(date)] CARABL_FINISHED" >> $L
