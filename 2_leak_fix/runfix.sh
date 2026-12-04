set -e
M=$1; export SPLIT_SEED=$2
SAVE=1 LEAK=0 python3 mkcease2_fix.py $M
python3 fixc2.py $M
python3 linkfeat_x.py $M; python3 linkfeat2_x.py $M; python3 ctx3feat_x.py $M; rm -f Pc2_$M.npy
python3 mkcease2t_fix.py $M; python3 c2tfeat_x.py $M; rm -f Pc2t_$M.npy
python3 mkcease3_fix.py $M; python3 c3feat_x.py $M; rm -f Pc3_$M.npy
python3 ctx2feat_x.py $M
echo FIXDONE $M
