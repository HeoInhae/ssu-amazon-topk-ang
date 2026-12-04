import sys, numpy as np, pyarrow.parquet as pq
sys.path.insert(0,'.'); from feats import load_split, NI
for mode,seed in [('val',42),('val2',7)]:
    t,tr,va=load_split(seed)
    avg=np.round(tr.groupby('item_id').rating.mean().reindex(range(NI)).fillna(0).values,1).astype(np.float32)
    it=pq.read_table(f'cand8_{mode}.parquet',columns=['item_id']).column(0).to_numpy()
    np.save(f'fixavg_{mode}.npy',avg[it]); print(mode,'saved')
