# rerun of the 9 FJ ablation jobs that the queue's duplicate check (missing REGION) had dropped: wait, sync, FJ main summary again
D=/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120; R=$D/output/proto/swode
F=/shared_data_ssd3/liying/fujian_proto/output/proto/swode; L=$D/output/carabl_after2.log
until ssh v1006001 "grep -q \"ALL DONE\" ~/wind_proto/output/queue_fjh1.log" && ssh v1006002 "grep -q \"ALL DONE\" ~/wind_proto/output/queue_fjh2.log"; do sleep 300; done
echo "[$(date)] queues done" >> $L
for n in 1 2; do ssh v100600$n "grep \" done \" ~/wind_proto/output/queue_fjh$n.log" >> $L; done
for n in 1 2; do
  rsync -a --include="*car*" --exclude="*" v100600$n:wind_proto/output_fj/proto/swode/ $F/
  rsync -a --include="*car*" --exclude="*" v100600$n:wind_proto/output/proto/swode/ $R/
done
echo "[$(date)] synced" >> $L
cd $D/code; P=../../../.runtime/chronos/bin/python
echo "=== FJ main" >> $L; REGION=FJ SEEDSET=main REF=J_SW_cdea_car_nt $P prov_summary.py >> $L 2>&1
cp $F/prov_summary_FJ_main_ref_J_SW_cdea_car_nt.json $D/output_summary/
echo "[$(date)] CARABL2_FINISHED" >> $L
