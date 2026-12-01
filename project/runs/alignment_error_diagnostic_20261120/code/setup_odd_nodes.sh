# run on 4090: prepare v1006001 / v1006002 for the retrained odd-month baselines (queue oddn1 / oddn2)
S=/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120; F=/shared_data_ssd3/liying/fujian_proto
for n in 1 2; do N=v100600$n
  ssh -n $N 'H=~/wind_proto; for p in "output:output_odd" "output_fj:output_fj_odd"; do s=${p%%:*}; d=${p#*:}; mkdir -p $H/$d/proto/swode; for f in $H/$s/proto/*; do [ -f $f ] && ln -sfn $f $H/$d/proto/; done; done; mkdir -p $H/odd_ck/{JL_a,JL_b,JL_c,JL_res,FJ_a,FJ_b,FJ_c,FJ_res}; ls $H/output_odd/proto | wc -l; ls $H/output_fj_odd/proto | wc -l'
  # stage-1 nets (CDIF) from the three candidate dirs, in the same order as on 4090
  rsync -a --include='stage1_J53_roll_esw_s*.pt' --exclude='*' $S/output/proto/swode/ $N:wind_proto/odd_ck/JL_a/
  rsync -a --include='stage1_J53_roll_esw_s*.pt' --exclude='*' $S/output/ck_v1/ $N:wind_proto/odd_ck/JL_b/
  rsync -a --include='stage1_J53_roll_esw_s*.pt' --exclude='*' $S/output/ck_v2/ $N:wind_proto/odd_ck/JL_c/
  rsync -a --include='stage1_J53_roll_esw_s*.pt' --exclude='*' $F/output/proto/swode/ $N:wind_proto/odd_ck/FJ_a/
  rsync -a --include='stage1_J53_roll_esw_s*.pt' --exclude='*' $F/ck_v1/ $N:wind_proto/odd_ck/FJ_b/
  rsync -a --include='stage1_J53_roll_esw_s*.pt' --exclude='*' $F/ck_v2/ $N:wind_proto/odd_ck/FJ_c/
  # stored even-month results of the same runs (CDIF checkpoint pick via J_WODE_cop; reproduction info for the retrained baselines)
  for v in J_WODE_cop J_CDIF J_HET J_QR J_DARc; do
    rsync -a --include="result_f*_s*_roll_esw_${v}.json" --exclude='*' $S/output/proto/swode/ $N:wind_proto/odd_ck/JL_res/
    rsync -a --include="result_f*_s*_roll_esw_${v}.json" --exclude='*' $F/output/proto/swode/ $N:wind_proto/odd_ck/FJ_res/; done
  scp -q $S/code/swode_joint.py $S/code/det_joint.py $S/code/baselines_joint.py $S/code/odd_eval.py $S/code/gpu_queue.py $S/code/redo_oddn$n.txt $N:wind_proto/code/
  ssh -n $N "md5sum ~/wind_proto/code/swode_joint.py ~/wind_proto/code/odd_eval.py | cut -c1-12; ls ~/wind_proto/odd_ck/JL_a ~/wind_proto/odd_ck/FJ_c | wc -l; ls ~/wind_proto/odd_ck/JL_res | wc -l"
done
