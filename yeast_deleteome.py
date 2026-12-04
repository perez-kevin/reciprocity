import numpy as np, csv
from scipy.stats import spearmanr
Y=str(__import__('pathlib').Path(__file__).resolve().parent / 'data') + '/'
d=np.load(Y+'processed/kemmeren2014.npz',allow_pickle=True)
M,P,T,MU=d['M'].astype(float),d['P'],list(d['transcripts']),list(d['mutants'])
row={t:i for i,t in enumerate(T)}
pos={}
for r in csv.reader(open(Y+'raw/sgd/SGD_features.tab'),delimiter='\t'):
    if len(r)>11 and r[3] and r[8] and r[9]:
        try: pos[r[3]]=(r[8],min(int(r[9]),int(r[10])),max(int(r[9]),int(r[10])))
        except ValueError: pass
WIN=10000
chrom={}
for t in T:
    if t in pos: chrom.setdefault(pos[t][0],[]).append((pos[t][1],pos[t][2],row[t]))
def near(g):
    """transcript rows of g itself and of genes within WIN bp of it"""
    out={row[g]} if g in row else set()
    if g in pos:
        c,s,e=pos[g]
        out|={i for a,b,i in chrom.get(c,[]) if b>s-WIN and a<e+WIN}
    return np.array(sorted(out),int)
NEAR={g:near(g) for g in MU}
print('median transcripts masked per deletion',np.median([len(v) for v in NEAR.values()]))
cols=[j for j,m in enumerate(MU) if m in row]
nsig=((np.abs(M)>np.log2(1.7))&(P<0.05)).sum(0)
rng=np.random.default_rng(0)
folds=np.array_split(rng.permutation(cols),10)
out=[]
for f in folds:
    test=set(f); tr=[j for j in range(M.shape[1]) if j not in test]
    Mt=M[:,tr].copy()
    for c,j in enumerate(tr): Mt[NEAR[MU[j]],c]=np.nan        # mask each training deletion's own locus
    mean=np.nanmean(Mt,1); R=np.nan_to_num(Mt-mean[:,None])
    Zr=M[:,tr]-M[:,tr].mean(1,keepdims=True); Zr/=np.linalg.norm(Zr,axis=1,keepdims=True)+1e-9
    trg=[c for c,j in enumerate(tr) if MU[j] in row]
    Ztr=np.array([Zr[row[MU[tr[c]]]] for c in trg]); Rtr=R[:,trg]
    U=np.linalg.svd(R,full_matrices=False)[0]
    for j in f:
        g=MU[j]; keep=np.ones(len(T),bool); keep[NEAR[g]]=False
        s=Ztr@Zr[row[g]]
        y=M[keep,j]-mean[keep]
        o={'nsig':nsig[j],'g':g}
        idx=np.argsort(-s)[:150]; w=np.clip(s[idx],0,None)+1e-3
        p=(Rtr[:,idx]*w).sum(1)/w.sum()
        ridx=rng.choice(len(trg),150,replace=False); pr=Rtr[:,ridx].mean(1)
        for K in (0,1,3,10,30):
            Uk=U[keep,:K]
            def proj(v): return v-Uk@(Uk.T@v) if K else v
            yy=proj(y); o[f'pc{K}']=np.corrcoef(yy,proj(p[keep]))[0,1]; o[f'rand_pc{K}']=np.corrcoef(yy,proj(pr[keep]))[0,1]
        out.append(o)

import csv
name={}
for r in csv.reader(open(Y+'raw/sgd/SGD_features.tab'),delimiter='\t'):
    if len(r)>4 and r[3]: name[r[3]]=r[4] or r[3]
out.sort(key=lambda o:-o['pc10'])
print('top 40 by gene-specific r after 10 PCs:')
print(', '.join(f"{name.get(o['g'],o['g'])}({o['pc10']:.2f},{o['nsig']})" for o in out[:40]))
v=np.array([o['pc10'] for o in out]); print('n r>0.2',(v>0.2).sum(),'n r>0.3',(v>0.3).sum(),'n<-0.2',(v<-0.2).sum())
r=np.array([o['rand_pc10'] for o in out]); print('random: n>0.2',(r>0.2).sum(),'n<-0.2',(r<-0.2).sum())
import json; json.dump([{k:(float(x) if k!='g' else x) for k,x in o.items()} for o in out],open(__import__('pathlib').Path(__file__).resolve().parent/'results/yeast_deleteome.json','w'))
