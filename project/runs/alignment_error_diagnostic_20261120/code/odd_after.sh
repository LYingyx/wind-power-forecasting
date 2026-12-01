# independent odd-month test: wait for odd4090 (4090, checkpoint models) and oddn1 / oddn2 (nodes, retrained baselines) and for every
# odd_eval.py process on 4090 (jobs started by an earlier queue instance), rerun failed jobs once, sync node outputs, summaries
D=/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120; L=$D/output/odd_after.log
OJ=$D/output_odd/proto/swode; OF=/shared_data_ssd3/liying/fujian_proto/output_odd/proto/swode; P=../../../.runtime/chronos/bin/python; cd $D/code
alldone() { grep -q "ALL DONE" $D/output/queue_odd4090$1.log && [ "$(ps -eo args | grep -c '[o]dd_eval.py')" = 0 ] && for n in 1 2; do ssh -n v100600$n "grep -q \"ALL DONE\" ~/wind_proto/output/queue_oddn$n$1.log" || return 1; done; }
until alldone ""; do sleep 300; done
echo "[$(date)] pass 1 done" >> $L
nf=$(cat $D/output/queue_odd4090*.log | grep " done " | grep -vc "rc=0"); for n in 1 2; do nf=$((nf + $(ssh -n v100600$n "grep \" done \" ~/wind_proto/output/queue_oddn$n.log | grep -vc rc=0"))); done
echo "failed in pass 1: $nf" >> $L
if [ $nf -gt 0 ]; then   # finished jobs (log ends with DONE) are skipped by the queue
  setsid nohup $P gpu_queue.py odd4090 > $D/output/queue_odd4090_retry.log 2>&1 < /dev/null &
  for n in 1 2; do timeout 60 ssh -n v100600$n "cd ~/wind_proto/code && (setsid nohup ~/anaconda3/envs/chronos/bin/python gpu_queue.py oddn$n > ~/wind_proto/output/queue_oddn${n}_retry.log 2>&1 < /dev/null &) ; exit 0"; done
  sleep 120; until alldone "_retry"; do sleep 300; done
  echo "[$(date)] retry done" >> $L; grep " done " $D/output/queue_odd4090_retry.log | grep -v "rc=0" >> $L
  for n in 1 2; do ssh -n v100600$n "grep \" done \" ~/wind_proto/output/queue_oddn${n}_retry.log | grep -v rc=0" >> $L; done
fi
for n in 1 2; do rsync -a v100600$n:wind_proto/output_odd/proto/swode/ $OJ/; rsync -a v100600$n:wind_proto/output_fj_odd/proto/swode/ $OF/; done
echo "[$(date)] synced" >> $L
$P - >> $L 2>&1 <<'PY'
import json, glob
for d in ('/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output_odd/proto/swode/', '/shared_data_ssd3/liying/fujian_proto/output_odd/proto/swode/'):
    rows = [json.load(open(p)) for p in glob.glob(d + 'oddcheck_*.json')]; print(d, len(rows), 'jobs with check file')
    bad = 0
    for r in sorted(rows, key=lambda r: (r['variant'], str(r['seed']))):
        xs = [x for x in r['even_check_max_rel_diff'].values() if x is not None]; mx = max(xs) if xs else None
        if r.get('retrained'): print('  retrained', r['variant'], r['seed'], 'even-month CRPS vs stored run, max farm rel diff', None if mx is None else round(mx, 4))
        elif mx is None or mx > 2e-3: bad += 1; print('  CHECK FAILED', r['variant'], r['seed'], mx)
    print('  checkpoint models failing the even-month reproduction:', bad)
PY
for R in JL FJ; do S=$OJ; [ $R = FJ ] && S=$OF
  for ss in main rand; do
    echo "=== ODD $R $ss prov_summary" >> $L; ODDSUM=1 SUMDIR=$S REGION=$R SEEDSET=$ss REF=J_SW_cdea_car_nt $P prov_summary.py >> $L 2>&1
    echo "=== ODD $R $ss cover_multi" >> $L; ODDSUM=1 SUMDIR=$S REGION=$R SEEDSET=$ss OMP_NUM_THREADS=8 $P cover_multi.py >> $L 2>&1
  done; cp $S/prov_summary_*_odd.json $S/cover_multi_*_odd.json $D/output_summary/; done
echo "[$(date)] ODD_FINISHED" >> $L
