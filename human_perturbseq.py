"""Same reciprocity test on Replogle 2022 pseudobulk: does gene g's response row (its expression across other
knockdowns) predict the profile of knocking g down, beyond the shared axes? Target and genes within WIN bp masked."""
import numpy as np, json, sys
VC=str(__import__('pathlib').Path(__file__).resolve().parent / 'data/processed') + '/'
C=json.load(open(''+str(__import__('pathlib').Path(__file__).resolve().parent/'data/raw/ensembl_coords.json')+''))
WIN=int(sys.argv[2]) if len(sys.argv)>2 else 50000
d=np.load(VC+sys.argv[1]+'.npz',allow_pickle=True)
Y=d['Y'].astype(float).T          # genes x perturbations
genes=list(d['genes']); pe=list(d['pert_ensg']); sym=list(d['perts'])
Y=np.nan_to_num(Y)
row={g:i for i,g in enumerate(genes)}
bychr={}
for g in genes:
    if g in C: bychr.setdefault(C[g][0],[]).append((C[g][1],C[g][2],row[g]))
def near(g):
    s={row[g]} if g in row else set()
    if g in C:
        c,a,b,_=C[g]; s|={i for x,y,i in bychr.get(c,[]) if y>a-WIN and x<b+WIN}
    return np.array(sorted(s),int)
NEAR=[near(g) for g in pe]
cols=[j for j,g in enumerate(pe) if g in row]
nresp=(np.abs(Y)>1).sum(0)
rng=np.random.default_rng(0)
folds=np.array_split(rng.permutation(cols),10)
out=[]
for f in folds:
    test=set(f); tr=[j for j in range(Y.shape[1]) if j not in test]
    Mt=Y[:,tr].copy()
    for c,j in enumerate(tr): Mt[NEAR[j],c]=np.nan
    mean=np.nanmean(Mt,1); R=np.nan_to_num(Mt-mean[:,None])
    Zr=Y[:,tr]-Y[:,tr].mean(1,keepdims=True); Zr/=np.linalg.norm(Zr,axis=1,keepdims=True)+1e-9
    trg=[c for c,j in enumerate(tr) if pe[j] in row]
    Ztr=np.array([Zr[row[pe[tr[c]]]] for c in trg]); Rtr=R[:,trg]
    U=np.linalg.svd(R,full_matrices=False)[0]
    for j in f:
        keep=np.ones(len(genes),bool); keep[NEAR[j]]=False
        s=Ztr@Zr[row[pe[j]]]; y=Y[keep,j]-mean[keep]
        idx=np.argsort(-s)[:150]; w=np.clip(s[idx],0,None)+1e-3
        p=(Rtr[:,idx]*w).sum(1)/w.sum(); pr=Rtr[:,rng.choice(len(trg),150,replace=False)].mean(1)
        o={'g':sym[j],'nresp':int(nresp[j])}
        for K in (0,1,3,10,30):
            Uk=U[keep,:K]; proj=(lambda v:v-Uk@(Uk.T@v)) if K else (lambda v:v)
            yy=proj(y); o[f'pc{K}']=float(np.corrcoef(yy,proj(p[keep]))[0,1]); o[f'rand_pc{K}']=float(np.corrcoef(yy,proj(pr[keep]))[0,1])
        out.append(o)
A={k:np.array([o[k] for o in out]) for k in out[0] if k!='g'}
for lab,sel in (('all',A['nresp']>=0),('>=20 genes |z|>1',A['nresp']>=20),('>=200',A['nresp']>=200)):
    print(f'{sys.argv[1]} {lab}: n={sel.sum()}')
    for K in (0,1,3,10,30):
        print(f'   PCs removed {K:2d}: neighbours {np.nanmean(A[f"pc{K}"][sel]):+.3f} (frac>0 {np.mean(A[f"pc{K}"][sel]>0):.2f})   random {np.nanmean(A[f"rand_pc{K}"][sel]):+.3f}')
out.sort(key=lambda o:-o['pc10'])
print('top 40:',', '.join(f"{o['g']}({o['pc10']:.2f})" for o in out[:40]))
json.dump(out,open(str(__import__('pathlib').Path(__file__).resolve().parent/'results'/f'human_{sys.argv[1]}.json'),'w'))
