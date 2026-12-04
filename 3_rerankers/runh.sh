export FIX=1 FIXRN=1 DROP=rev_uv,rev_uiv,rev_uv_z,rev_uiv_z
for t in "lgb_rank 0,1,2,3" "lgb_bin 0,1,2,3,4" "xgb 0,1,2"; do set -- $t; python3 train3s.py $1 $2 h21 "['embf','embf2','cttf','freedomf','nbrf','c3f','mixf','linkf','bridgef','revf','featx','linkf2','nbrate','c2tf','embfm','embfm2','ctxf']" && python3 pred21h.py $1; done
rm -f tmp_h21_*
for t in "lgb_rank 0,1,2,3" "lgb_bin 0,1,2,3,4" "xgb 0,1,2"; do set -- $t; python3 train3s.py $1 $2 h22 "['embf','embf2','cttf','freedomf','nbrf','c3f','mixf','linkf','bridgef','revf','featx','linkf2','nbrate','c2tf','embfm','embfm2','ctxf','ctx2f']" && python3 pred22h.py $1; done
rm -f tmp_h22_*
echo ALLDONE
