import sys; sys.path.insert(0,'.'); from feats import *; from models import cease
t,tr,va=load_split(); X=mat(t if sys.argv[1]=='full' else tr); cease(X,sys.argv[1]); print('ok')
