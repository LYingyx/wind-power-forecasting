# 10 extra random seeds (seed set 3: SeedSequence(20261130), >>1; held-out week i % 6) for the contrasts that are within seed noise:
# CAR, OU (cdeaU), no slow offset (cdea), no short diffusion (car_nb), Gaussian + copula (J_HET). One job trains and evaluates on
# the even months (check_even/, 50 members) and the odd months (200 members), TRAINTEST=1 in swode_joint.py.
#   bash mk_seed_jobs.sh   -> redo_sdn1.txt, redo_sdn2.txt (v1006001 / v1006002, 3 : 2 split), redo_sd4090.txt (empty unless filled by hand)
H=/home/liying/wind_proto
SEEDS="1413330150 1500712865 1619356827 764270274 1557696571 1516448081 1050366149 209650720 867708627 404949457"
i=0; : > redo_sdn.txt
for sd in $SEEDS; do ho=$((i % 6)); i=$((i + 1))
  for r in JL FJ; do
    if [ $r = JL ]; then E="PROTO_OUT=$H/output_odd"; else E="REGION=FJ PROTO_OUT=$H/output_fj_odd"; fi
    for a in J_SW_cdea_car:car J_SW_cdeaU:U J_SW_cdea:noU J_SW_cdea_car_nb:nb; do
      echo "swode_joint.py J53 ${a%:*} $sd _SD${r}${a#*:} JESI=1 JNT=1 RSEED=1 HOLDOFF=$ho ODDTEST=1 TRAINTEST=1 NENS=200 $E" >> redo_sdn.txt; done
    echo "swode_joint.py J53 J_HET $sd _SD${r}het JESI=1 RSEED=1 HOLDOFF=$ho ODDTEST=1 TRAINTEST=1 NENS=200 $E" >> redo_sdn.txt
  done; done
awk "NR % 5 < 3" redo_sdn.txt > redo_sdn1.txt; awk "NR % 5 >= 3" redo_sdn.txt > redo_sdn2.txt
