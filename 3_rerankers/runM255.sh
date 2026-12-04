while ! grep -q ABLDONE abl.log; do sleep 15; done
export FIX=1 FIXRN=1 DROP=rev_uv,rev_uiv,rev_uv_z,rev_uiv_z
for job in "21 lgb_bin" "22 lgb_bin" "21 lgb_rank" "22 lgb_rank"; do set -- $job
  python3 trainL3.py $1 $2 255 0 M && python3 predL.py $1 ${2}255 M
done
echo M255DONE
