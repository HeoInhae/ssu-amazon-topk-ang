export FIX=1 FIXRN=1 DROP=rev_uv,rev_uiv,rev_uv_z,rev_uiv_z
for job in "21 lgb_bin63" "21 lgb_rank63" "22 lgb_bin63" "22 lgb_rank63"; do set -- $job
  python3 trainL.py $1 $2 0,1 && python3 predL.py $1 $2
done
echo LDONE
