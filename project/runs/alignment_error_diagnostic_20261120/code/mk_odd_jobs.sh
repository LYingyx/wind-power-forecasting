# job lists of the independent odd-month test
#   bash mk_odd_jobs.sh 4090  > redo_odd4090.txt   checkpoint models (inference only, stored weights on 4090)
#   bash mk_odd_jobs.sh node  > redo_oddn.txt      baselines without stored weights (retrained): J_HET, J_QR, J_CDIF, J_DARc, on v1006001 / v1006002
#                                                  (split: odd lines -> oddn1, even lines -> oddn2)
MODE=${1:-4090}
S=/shared_data_ssd2/liying/wind_cluster_project_20261018/project/runs/alignment_error_diagnostic_20261120; F=/shared_data_ssd3/liying/fujian_proto; H=/home/liying/wind_proto
MAIN="0 1 2 3 4"; RAND="271164688:0 621370680:1 1581198921:2 1842263487:4 1772121561:5"
envj() {
  if [ $MODE = node ]; then
    if [ $1 = JL ]; then echo "PROTO_OUT=$H/output_odd CKDIRS=$H/odd_ck/JL_a:$H/odd_ck/JL_b:$H/odd_ck/JL_c RESDIR=$H/odd_ck/JL_res NENS=200"
    else echo "REGION=FJ PROTO_OUT=$H/output_fj_odd CKDIRS=$H/odd_ck/FJ_a:$H/odd_ck/FJ_b:$H/odd_ck/FJ_c RESDIR=$H/odd_ck/FJ_res NENS=200"; fi
  elif [ $1 = JL ]; then echo "PROTO_OUT=$S/output_odd CKDIRS=$S/output/proto/swode:$S/output/ck_v1:$S/output/ck_v2 RESDIR=$S/output/proto/swode NENS=200"
  else echo "REGION=FJ PROTO_OUT=$F/output_odd CKDIRS=$F/output/proto/swode:$F/ck_v1:$F/ck_v2 RESDIR=$F/output/proto/swode NENS=200"; fi; }
add() { # variant tag jnt seedset
  for r in JL FJ; do E=$(envj $r); J=""; [ "$3" = 1 ] && J=" JNT=1"
    for sd in $MAIN; do echo "odd_eval.py J53 $1 $sd _ODD${r}$2 JESI=1$J $E"; done
    if [ "$4" = both ]; then for p in $RAND; do echo "odd_eval.py J53 $1 ${p%:*} _ODD${r}R$2 JESI=1$J RSEED=1 HOLDOFF=${p#*:} $E"; done; fi; done; }
if [ $MODE = node ]; then
  add J_HET het 0 both; add J_QR qr 0 both; add J_CDIF cdif 0 both; add J_DARc dar 0 main
else
  add J_SW_cdea_car car 1 both
  add J_TS_Transformer tsTr 1 both; add J_TS_TCN tsTCN 1 both; add J_CDEdet cd 1 both; add J_WODE_cop wc 0 both
  add J_GRUlin gl 1 main; add J_GRUhr ghr 1 main
  for t in TiDE TFT NBEATSx TimeXer DLinear; do add J_TS_$t ts$t 1 main; done
  add J_SW_cdeaU U 1 both; add J_SW_cdea noU 1 both; add J_SW_cdea_car_cs ccs 1 both
  for a in J_SW_cdea_car_nb:nb J_SW_cdea_car_noF:noF J_SW_cdea_car_Fnu:Fnu J_SW_cde_car:cde J_SW_cde_car_Fnu:cdeFnu J_SW_sg_car:sg J_SW_cdea_car_spl:spl J_SW_cdea_bt:bt; do add ${a%:*} ${a#*:} 1 main; done
fi
