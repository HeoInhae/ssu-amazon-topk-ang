export FIX=1 FIXRN=1 DROP=rev_uv,rev_uiv,rev_uv_z,rev_uiv_z
for job in "21 lgb_bin" "22 lgb_bin" "21 lgb_rank" "22 lgb_rank"; do set -- $job
  python3 trainL3.py $1 $2 63 0,1 M && python3 predL.py $1 ${2}63 M
done
echo MDONE
