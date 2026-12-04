export FIX=1 FIXRN=1 DROP=rev_uv,rev_uiv,rev_uv_z,rev_uiv_z
for t in "lgb_rank 0,1,2,3,4" "lgb_bin 0,1,2,3,4,5" "xgb 0,1,2,3" "cat 0"; do set -- $t; python3 train21g.py $1 $2 && python3 pred21g.py $1; done
for t in "lgb_rank 0,1,2,3,4" "lgb_bin 0,1,2,3,4,5" "xgb 0,1,2,3"; do set -- $t; python3 train22g.py $1 $2 && python3 pred22g.py $1; done
python3 train19g.py cat 0 && python3 pred19g.py cat
echo ALLDONE
