import sys; sys.path.insert(0,'.'); from feats import *; from models import *
t,_,_=load_split(); X=mat(t); w=sys.argv[1]
if w=='lgcn': lightgcn(X,'full',epochs=25,lr=5e-3)
if w=='ials': ials(X,'full',factors=128,reg=0.05,alpha=10)
if w=='vae': multvae(X,'full',epochs=int(sys.argv[2]))
print('done',w,flush=True)
