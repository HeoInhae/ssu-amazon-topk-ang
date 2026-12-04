set -e
export SPLIT_SEED=23 CAND=7 TRAIN_LGCN=1
S=val4
python3 ctt.py $S 40
LR=3e-3 python3 freedom.py $S 50
python3 mkcease.py $S
SAVE=1 LEAK=0 python3 mkcease2_fix.py $S
python3 candgen9.py $S 200
python3 addscore.py $S iknn; python3 addscore.py $S cease
python3 linkfeat.py $S; python3 linkfeat2.py $S
rm -f P_$S.npy Pc_$S.npy Pc2_$S.npy
python3 addfeat8.py $S
python3 -c "import sys,numpy as np,pyarrow.parquet as pq; sys.path.insert(0,'.'); from feats import load_split,NI; t,tr,va=load_split(23); avg=np.round(tr.groupby('item_id').rating.mean().reindex(range(NI)).fillna(0).values,1).astype(np.float32); it=pq.read_table('cand8_val4.parquet',columns=['item_id']).column(0).to_numpy(); np.save('fixavg_val4.npy',avg[it]); print('fixavg val4')"
python3 embfeat.py $S; python3 embfeat2.py $S
MODEL=ctt python3 mfeat.py $S; MODEL=freedom python3 mfeat.py $S
python3 nbrfeat.py $S
python3 mixfeat.py $S
python3 mkcease3_fix.py $S; python3 c3feat.py $S; rm -f Pc3_$S.npy
python3 bridge.py $S; python3 revfeat.py $S
python3 featx.py $S; python3 nbrate.py $S
python3 mkcease2t_fix.py $S; python3 c2tfeat.py $S; rm -f Pc2t_$S.npy
python3 embfeat_m.py $S; python3 embfeat2_m.py $S
python3 ctxfeat.py $S; python3 ctx2feat.py $S
echo FEATDONE
