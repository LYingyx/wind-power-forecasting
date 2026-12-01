D=/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120; R=$D/output/proto/swode
F=/shared_data_ssd3/liying/fujian_proto/output/proto/swode; L=$D/output/gh_after.log
until grep -q "ALL DONE" $R/queue_fjf4090.log && ssh v1006001 'grep -q "ALL DONE" ~/wind_proto/output/proto/swode/queue_fjf1.log' && ssh v1006002 'grep -q "ALL DONE" ~/wind_proto/output/proto/swode/queue_fjf2.log'; do sleep 300; done
echo "[$(date)] queues done" >> $L
grep " done " $R/queue_fjf4090.log >> $L; for n in 1 2; do ssh v100600$n "grep ' done ' ~/wind_proto/output/proto/swode/queue_fjf$n.log" >> $L; done
for n in 1 2; do
  rsync -a --include="*gH*" --include="result_*" --include="ens_*" --include="detresult_*" --exclude="*" v100600$n:wind_proto/output_fj/proto/swode/ $F/
  rsync -a --include="*gH*" --include="result_*" --include="ens_*" --exclude="*" v100600$n:wind_proto/output/proto/swode/ $R/
done
echo "[$(date)] synced" >> $L
cd $D/code && ../../../.runtime/chronos/bin/python gh_check.py >> $L 2>&1
echo "[$(date)] GH_CHECK_FINISHED" >> $L
