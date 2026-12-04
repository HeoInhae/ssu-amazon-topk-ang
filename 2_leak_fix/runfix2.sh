set -e
for M in val val2; do
  if [ $M = val ]; then export SPLIT_SEED=42; else export SPLIT_SEED=7; fi
  python3 mkcease2t_fix.py $M; python3 c2tfeat_x.py $M; rm -f Pc2t_$M.npy
  python3 mkcease3_fix.py $M; python3 c3feat_x.py $M; rm -f Pc3_$M.npy
done
echo PART1DONE
for M in val val2; do
  if [ $M = val ]; then export SPLIT_SEED=42; else export SPLIT_SEED=7; fi
  python3 ctx3feat_x.py $M; rm -f Pc2_$M.npy; python3 ctx2feat_x.py $M
done
echo ALLDONE
