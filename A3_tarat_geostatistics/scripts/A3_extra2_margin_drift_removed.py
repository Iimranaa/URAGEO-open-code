"""A3 additional validation (v15): block cross-validation with a margin, linear or quadratic drift, prediction of removed boreholes.
Runs on the synthetic table by default (URAGEO_DATA_CSV to change). Output: outputs/A3/res/a3_extra2_results.json"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, json
from scipy import spatial, stats
from scipy.optimize import curve_fit
rng=np.random.default_rng(2026)
REPO=Path(__file__).resolve().parents[2]
d=pd.read_csv(os.environ.get("URAGEO_DATA_CSV",REPO/"data_synthetic"/"tarat_boreholes_synthetic.csv")); d["PC1"]=d.PC1_calc
XYall=d[['x','y']].values; n=len(d)
def sph(h,c0,c,a): h=np.asarray(h,float); r=np.minimum(h/a,1); return np.where(h>0,c0+c*(1.5*r-.5*r**3),0)
def expo(h,c0,c,a): h=np.asarray(h,float); return np.where(h>0,c0+c*(1-np.exp(-3*h/a)),0)
def gaus(h,c0,c,a): h=np.asarray(h,float); return np.where(h>0,c0+c*(1-np.exp(-3*(h/a)**2)),0)
MODELS={'spherical':sph,'exponential':expo,'gaussian':gaus}
def evario(XY,z,lag=100,maxd=1500):
    D=spatial.distance.pdist(XY); g=0.5*spatial.distance.pdist(z[:,None],'sqeuclidean')
    ok=D<=maxd; D=D[ok]; g=g[ok]; b=(D//lag).astype(int); nb=b.max()+1
    N=np.bincount(b,minlength=nb); G=np.bincount(b,weights=g,minlength=nb)/np.maximum(N,1); H=np.bincount(b,weights=D,minlength=nb)/np.maximum(N,1); m=N>=30
    return H[m],G[m],N[m]
def fit(H,G,N):
    best=None; v=G.max()
    for nm,f in MODELS.items():
        try: p,_=curve_fit(f,H,G,p0=[G[0]*.5,max(v-G[0]*.5,1e-9),500],sigma=G/np.sqrt(N),bounds=([0,1e-12,40],[v*2,v*3,4000]),maxfev=20000)
        except Exception: continue
        sse=np.sum(N*((G-f(H,*p))/np.maximum(G,1e-12))**2)
        if best is None or sse<best[3]: best=(nm,f,p,sse)
    return best
def krige(XYt,zt,f,p,T,nn=24):
    nn=min(nn,len(zt)); tree=spatial.cKDTree(XYt); dist,ix=tree.query(T,k=nn)
    P=XYt[ix]; DD=np.linalg.norm(P[:,:,None,:]-P[:,None,:,:],axis=3); Gm=f(np.maximum(DD,1e-6),*p); Gm[:,np.arange(nn),np.arange(nn)]=0
    A=np.ones((len(T),nn+1,nn+1)); A[:,:nn,:nn]=Gm; A[:,nn,nn]=0; b=np.ones((len(T),nn+1)); b[:,:nn]=f(np.maximum(dist,1e-6),*p)
    s=np.linalg.solve(A,b[:,:,None])[:,:,0]; return (s[:,:nn]*zt[ix]).sum(1)
def refit(XY,z,detr=False):
    H,G,N=evario(XY,z); nm,f,p,_=fit(H,G,N); return nm,f,p
def skill(pred,z,ref): return 1-np.mean((pred-z)**2)/np.mean((ref-z)**2)
R={}
VARS={'puiss_m':'thickness','toit_m':'roof depth','PC1':'PC1'}
# ---- 1. spatial block CV with per-fold variogram refit + buffer
def blockcv(k,B,buf=0,refit_each=True):
    z=d[k].values.astype(float); bx=((d.x-d.x.min())//B).astype(int).values; by=((d.y-d.y.min())//B).astype(int).values
    bid=bx*1000+by; ids=np.unique(bid); pred=np.full(n,np.nan); meanp=np.full(n,np.nan)
    nm0,f0,p0=refit(XYall,z)
    for b in ids:
        te=np.where(bid==b)[0]; 
        if buf>0:
            tr_mask=spatial.cKDTree(XYall[te]).query(XYall)[0]>buf
        else: tr_mask=bid!=b
        tr=np.where(tr_mask)[0]
        if len(tr)<100: continue
        if refit_each: nm,f,p=refit(XYall[tr],z[tr])
        else: f,p=f0,p0
        pred[te]=krige(XYall[tr],z[tr],f,p,XYall[te]); meanp[te]=z[tr].mean()
    m=~np.isnan(pred); return dict(B=B,buf=buf,n=int(m.sum()),rmse=float(np.sqrt(np.mean((pred[m]-z[m])**2))),rmse_mean=float(np.sqrt(np.mean((meanp[m]-z[m])**2))),skill=float(skill(pred[m],z[m],meanp[m])),r=float(np.corrcoef(pred[m],z[m])[0,1]))
# ---- 2. thinning experiment (LOO, variogram refit)
def loo(XY,z,f,p):
    tree=spatial.cKDTree(XY); nn=min(24,len(z)-1); dist,ix=tree.query(XY,k=nn+1); ix=ix[:,1:]; dist=dist[:,1:]
    P=XY[ix]; DD=np.linalg.norm(P[:,:,None,:]-P[:,None,:,:],axis=3); Gm=f(np.maximum(DD,1e-6),*p); Gm[:,np.arange(nn),np.arange(nn)]=0
    A=np.ones((len(XY),nn+1,nn+1)); A[:,:nn,:nn]=Gm; A[:,nn,nn]=0; b=np.ones((len(XY),nn+1)); b[:,:nn]=f(np.maximum(dist,1e-6),*p)
    s=np.linalg.solve(A,b[:,:,None])[:,:,0]; return (s[:,:nn]*z[ix]).sum(1)
def thin_mind(mind,seed):
    r=np.random.default_rng(seed); order=r.permutation(n); keep=[]; tree=None
    pts=[]
    for i in order:
        if not pts or np.min(np.linalg.norm(np.array(pts)-XYall[i],axis=1))>=mind: pts.append(XYall[i]); keep.append(i)
    return np.array(keep)
out={}
for k in VARS:
    for B in(500,1000,1500):
        for buf in(0,100,250):
            r=blockcv(k,B,buf);out[f'{k}_{B}_{buf}']=r;print(k,B,buf,r['n'],round(r['skill'],2),round(r['rmse'],2),flush=True)
def drift(XY,o,c=None):
    c=np.median(XYall,axis=0)
    a=(XY[:,0]-c[0])/1e3;b=(XY[:,1]-c[1])/1e3;M=[np.ones(len(a)),a,b]
    if o==2:M+=[a*a,a*b,b*b]
    return np.column_stack(M)
for k in('puiss_m','toit_m','PC1'):
    z=d[k].values.astype(float)
    for o in(1,2):
        for B in(500,1000,1500):
            bid=(((d.x-d.x.min())//B)*1000+(d.y-d.y.min())//B).values;pr=np.zeros(n);mn=np.zeros(n);tp=np.zeros(n)
            for b in np.unique(bid):
                te=bid==b;tr=~te;c,*_=np.linalg.lstsq(drift(XYall[tr],o),z[tr],rcond=None);rs=z[tr]-drift(XYall[tr],o)@c
                nm,f,p=refit(XYall[tr],rs);tp[te]=drift(XYall[te],o)@c;pr[te]=tp[te]+krige(XYall[tr],rs,f,p,XYall[te]);mn[te]=z[tr].mean()
            print('regression-kriging',k,'ordre',o,B,round(skill(pr,z,mn),2),round(np.sqrt(np.mean((pr-z)**2)),2),'tendance seule',round(skill(tp,z,mn),2),flush=True);out[f'rk_{k}_{o}_{B}']=[skill(pr,z,mn),float(np.sqrt(np.mean((pr-z)**2)))]
for k in('puiss_m','toit_m'):
    z=d[k].values.astype(float)
    for md in(70,140,210,280):
        R_=[];
        for s in range(10):
            ix=thin_mind(md,s);te=np.setdiff1d(np.arange(n),ix);nm,f,p=refit(XYall[ix],z[ix]);q=krige(XYall[ix],z[ix],f,p,XYall[te]);R_.append((len(ix),np.sqrt(np.mean((q-z[te])**2)),skill(q,z[te],z[ix].mean())))
        a=np.array(R_);print('retirés',k,md,a.mean(0).round(2),a.std(0).round(2),flush=True);out[f'removed_{k}_{md}']=a.mean(0).tolist()
O=Path(os.environ.get("URAGEO_OUTPUT",REPO/"outputs"/"A3"))/"res"; O.mkdir(parents=True,exist_ok=True)
json.dump(out,open(O/"a3_extra2_results.json","w"),indent=1,default=float)
