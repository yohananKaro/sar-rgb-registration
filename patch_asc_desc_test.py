"""
patch_asc_desc_test.py
Per-patch accuracy of the classical method against a BIAS-REDUCED truth:
truth = average of the scene offsets measured against ASC and against DESC SAR.
Reports: patch measured vs ASC only, vs DESC only, and the per-patch average of both.
"""
import os,sys,glob,numpy as np,cv2
sys.argv=sys.argv[:1]
from patch_consistency_test import load,stretch,cfog,measure_patches
HERE=os.path.dirname(os.path.abspath(__file__))
RAW2=os.environ.get("RAW2", os.path.join(HERE,"data","raw_v2")); T=128
E={'asc':[], 'desc':[], 'avg':[]}; C={'asc':[], 'desc':[], 'avg':[]}
for d in sorted(glob.glob(RAW2+'/*')):
    p={k:f'{d}/{k}.tif' for k in ['S2_RGB','S1_ASC','S1_DESC']}
    if not all(os.path.exists(v) for v in p.values()) or os.path.getsize(p['S2_RGB'])<1e6: continue
    gray=load(p['S2_RGB']).mean(-1); M={}
    for k in ['S1_ASC','S1_DESC']:
        vv=load(p[k])[...,0]; valid=np.isfinite(vv)&(gray>0)
        vvf=np.where(np.isfinite(vv),vv,np.nanmedian(vv)).astype(np.float32)
        M[k]={(y,x):(dx,dy,c) for y,x,dx,dy,c in measure_patches(gray,cfog(stretch(cv2.medianBlur(vvf,5))),valid,T)}
    keys=sorted(set(M['S1_ASC'])&set(M['S1_DESC']))
    a=np.array([M['S1_ASC'][k] for k in keys]); b=np.array([M['S1_DESC'][k] for k in keys])
    def scene(z): ok=z[:,2]>=np.median(z[:,2]); return np.median(z[ok,:2],0)
    truth=(scene(a)+scene(b))/2          # bias-reduced reference
    avg=np.c_[(a[:,:2]+b[:,:2])/2, np.minimum(a[:,2],b[:,2])]
    for n,z in [('asc',a),('desc',b),('avg',avg)]:
        E[n]+=list(np.hypot(z[:,0]-truth[0],z[:,1]-truth[1])*10); C[n]+=list(z[:,2]>=np.median(z[:,2]))
for n in E:
    e=np.array(E[n]); c=np.array(C[n])
    print(f"{n:5} vs ASC/DESC-mid truth: CE90 all {np.percentile(e,90):5.1f} m | CE90 top50 {np.percentile(e[c],90):5.1f} m | median top50 {np.median(e[c]):4.1f} m | n={len(e)}")
