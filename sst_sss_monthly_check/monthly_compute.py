"""Per-month cross-channel correlation of the real gulfstream fields, in the
anomaly space of prior_gulfstream_256_anneal_ft_hisig, weighted the way the
eval's stride-64 256-tiles weight the frame. Streams frames; writes an npz."""
import sys, json, numpy as np, zarr
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, ".")
from diffusion.data import evaluate_climatology, _doy_angle
from eval import kernels as K
EV="aws_runs/runs/prior_gulfstream_256_anneal_ft_hisig/checkpoints/eval_step1260000/samples_256.npz"
VARS=["ssh","sst","sss","uag","vag","tau_x","tau_y"]
root="/unity/f1/ozavala/DATA/ATLc0.02_exp_04.3/datasets/"
man=json.load(open(root+"gulfstream_manifest.json"))
stores=[(s["global_hour_offset"], s["n_hours"], zarr.open(root+s["path"],mode="r"), s["month"]) for s in man["stores"].values()]
times=np.concatenate([np.asarray(z["coords/time"][:]) for _,_,z,_ in stores]).astype(np.float64)
ang_all=_doy_angle(times)
c=np.load("diffusion/_clim_cache.npz",allow_pickle=True); keys=list(c["__keys__"])
CS=[]
for v in VARS:
    i=[j for j,k in enumerate(keys) if k.startswith(f"gulfstream::{v}|")][0]
    CS.append((c[f"coef::{i}"], float(c[f"std::{i}"])))
def locate(h):
    for off,n,z,mo in stores:
        if off<=h<off+n: return z,h-off,mo
def frame(h):
    z,i,mo=locate(h)
    out=np.empty((7,576,936),np.float32)
    for j,v in enumerate(VARS):
        coef,s=CS[j]
        out[j]=(np.asarray(z[f"dynamic/{v}"][i])-evaluate_climatology(coef,float(ang_all[h])))/s
    return out,mo
d=np.load(EV,allow_pickle=True)
for i in range(4):
    h=int(d["real_days"][i]); y,x=map(int,d["real_pos"][i]); a,_=frame(h)
    print("validate hour",h,"max|diff| per channel",np.round(np.nanmax(np.abs(a[:,y:y+256,x:x+256]-d["real_norm"][i]),axis=(1,2)),6))
ys=np.arange(0,321,64); xs=np.arange(0,641,64)
wy=np.zeros(576); wx=np.zeros(936)
for y in ys: wy[y:y+256]+=1
for x in xs: wx[x:x+256]+=1
W=np.outer(wy,wx)
hours=np.arange(0,4343,8)          # Jan..Jun (drops the single day of July)
acc={}; patch={}
def work(h):
    a,mo=frame(int(h))
    ok=np.isfinite(a).all(0); w=np.where(ok,W,0.0); a0=np.where(ok,a,0.0)
    v=a0.reshape(7,-1); ww=w.ravel()
    s0=ww.sum(); s1=v@ww; s2=(v*ww)@v.T
    pr=[]
    for y in ys:
        for x in xs:
            t=a[1,y:y+256:2,x:x+256:2].ravel(); s=a[2,y:y+256:2,x:x+256:2].ravel()
            k=np.isfinite(t)&np.isfinite(s)
            pr.append(np.corrcoef(t[k],s[k])[0,1])
    return int(h),mo,s0,s1,s2,pr
with ThreadPoolExecutor(12) as ex:
    for h,mo,s0,s1,s2,pr in ex.map(work,hours):
        for key in (mo, "train" if h<3493 else "val"):
            A=acc.setdefault(key,[0.0,np.zeros(7),np.zeros((7,7)),0]); A[0]+=s0; A[1]+=s1; A[2]+=s2; A[3]+=1
            patch.setdefault(key,[]).extend(pr)
out={}
for key,(s0,s1,s2,n) in acc.items():
    mu=s1/s0; cov=s2/s0-np.outer(mu,mu); sd=np.sqrt(np.diag(cov))
    out[f"corr_{key}"]=cov/np.outer(sd,sd); out[f"n_{key}"]=n; out[f"patch_{key}"]=np.array(patch[key])
    print(key,"frames",n,"sst-sss %.2f ssh-sst %.2f ssh-sss %.2f taux-tauy %.2f uag-taux %.2f | per-patch median %.2f"%(out[f"corr_{key}"][1,2],out[f"corr_{key}"][0,1],out[f"corr_{key}"][0,2],out[f"corr_{key}"][5,6],out[f"corr_{key}"][3,5],np.median(patch[key])))
R=d["real_norm"]; G=d["gen_norm"]; m=d["mask"]>0.5
land=np.all(R==0.0,axis=1)
out["corr_evalreal"]=K.corr_matrix(R,(~land)&m[None],seed=2); out["corr_gen"]=K.corr_matrix(G,m,seed=2)
out["patch_gen"]=np.array([np.corrcoef(G[i,1,::2,::2].ravel(),G[i,2,::2,::2].ravel())[0,1] for i in range(len(G))])
out["patch_evalreal"]=np.array([np.corrcoef(R[i,1,::2,::2].ravel(),R[i,2,::2,::2].ravel())[0,1] for i in range(len(R))])
print("eval real sst-sss %.2f (figure 0.12) | gen %.2f (figure 0.50) | weighted val-window %.2f"%(out["corr_evalreal"][1,2],out["corr_gen"][1,2],out["corr_val"][1,2]))
np.savez(sys.argv[1],vars=np.array(VARS),**out)
