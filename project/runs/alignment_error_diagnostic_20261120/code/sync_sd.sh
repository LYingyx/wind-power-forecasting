# pull the extra-seed (seed set 3) outputs of v1006001 / v1006002 into the 4090 odd-month trees (only files of these seeds)
S=/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120/output_odd/proto/swode
F=/shared_data_ssd3/liying/fujian_proto/output_odd/proto/swode
INC=''; for sd in 1413330150 1500712865 1619356827 764270274 1557696571 1516448081 1050366149 209650720 867708627 404949457; do INC="$INC --include=*_s${sd}_* --include=*_s${sd}.*"; done
for n in v1006001 v1006002; do
  rsync -a --include=*/ $INC --exclude=* $n:wind_proto/output_odd/proto/swode/ $S/
  rsync -a --include=*/ $INC --exclude=* $n:wind_proto/output_fj_odd/proto/swode/ $F/
done
for d in $S $F; do echo $d $(ls $d | grep -c 'result_f0_s\(1413330150\|1500712865\|1619356827\|764270274\|1557696571\|1516448081\|1050366149\|209650720\|867708627\|404949457\)_') $(ls $d/check_even | grep -c 'result_f0_s\(1413330150\|1500712865\|1619356827\|764270274\|1557696571\|1516448081\|1050366149\|209650720\|867708627\|404949457\)_'); done
