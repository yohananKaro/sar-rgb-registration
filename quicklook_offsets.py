"""
quicklook_offsets.py
For every city in data/raw: builds an RGB/SAR checkerboard image and estimates the
RGB->SAR shift with a classical method (CFOG-style orientation descriptors + NCC on
128px tiles, median over the best half of tiles). This is the classical BASELINE.
Output: data/quicklook/<city>_checkerboard.jpg and offsets.json
Requires: numpy, opencv-python, tifffile
"""
import sys, glob, os, numpy as np, cv2, tifffile, json, warnings
warnings.filterwarnings('ignore')
HERE=os.path.dirname(os.path.abspath(__file__))
RAW=sys.argv[1] if len(sys.argv)>1 else os.path.join(HERE,'data','raw')
OUT=sys.argv[2] if len(sys.argv)>2 else os.path.join(HERE,'data','quicklook'); os.makedirs(OUT,exist_ok=True)

def load(f):
    with tifffile.TiffFile(f) as t: return t.asarray().astype(np.float32)

def stretch(a,lo=2,hi=98):
    m=np.isfinite(a); p1,p2=np.percentile(a[m],[lo,hi]); b=np.clip((a-p1)/(p2-p1+1e-9),0,1); b[~m]=0; return b.astype(np.float32)

def cfog(img, nbins=9, sigma=1.5):
    gx=cv2.Sobel(img,cv2.CV_32F,1,0,ksize=3); gy=cv2.Sobel(img,cv2.CV_32F,0,1,ksize=3)
    mag=np.hypot(gx,gy); ang=np.mod(np.arctan2(gy,gx),np.pi)
    ch=[]
    for k in range(nbins):
        c=k*np.pi/nbins; w=np.maximum(0,np.cos(ang-c))**2*mag  # soft orientation bin
        ch.append(cv2.GaussianBlur(w,(0,0),sigma))
    d=np.stack(ch,-1); d/= (np.linalg.norm(d,axis=-1,keepdims=True)+1e-6); return d

def match(dA,dB,maxs=8):
    # dA: template from optical (center crop), dB: SAR window; SSD-free NCC summed over channels
    H,W,_=dA.shape; t=dA[maxs:H-maxs,maxs:W-maxs]
    score=np.zeros((2*maxs+1,2*maxs+1),np.float32)
    for c in range(dA.shape[2]):
        score+=cv2.matchTemplate(dB[...,c],t[...,c],cv2.TM_CCOEFF_NORMED)
    score/=dA.shape[2]
    iy,ix=np.unravel_index(np.argmax(score),score.shape)
    def sub(v,i,n):
        if 0<i<n-1:
            d=v[i-1]-2*v[i]+v[i+1]; return i+(0.5*(v[i-1]-v[i+1])/d if d!=0 else 0)
        return float(i)
    sy=sub(score[:,ix],iy,score.shape[0]); sx=sub(score[iy,:],ix,score.shape[1])
    s=np.sort(score.ravel()); peak=s[-1]
    return sx-maxs, sy-maxs, float(peak), score
res={}
for f in sorted(glob.glob(f'{RAW}/*_S2_RGB.tif')):
    city=os.path.basename(f).replace('_S2_RGB.tif','')
    rgb=load(f); sar=load(f.replace('S2_RGB','S1_SAR'))
    gray=rgb.mean(-1); vv=sar[...,0]
    valid=np.isfinite(vv)&(gray>0)
    vvf=np.where(np.isfinite(vv),vv,np.nanmedian(vv)); vvf=cv2.medianBlur(vvf.astype(np.float32),5)
    g=stretch(np.log1p(gray)); s=stretch(vvf)
    dO=cfog(g); dS=cfog(s)
    T=128; step=96; shifts=[]
    for y in range(0,g.shape[0]-T,step):
        for x in range(0,g.shape[1]-T,step):
            if valid[y:y+T,x:x+T].mean()<0.95: continue
            a=dO[y:y+T,x:x+T]; b=dS[y:y+T,x:x+T]
            # use full SAR window and optical template cropped: shift = where optical content sits in SAR
            dx,dy,pk,_=match(a,b)
            shifts.append((dx,dy,pk))
    sh=np.array(shifts); good=sh[sh[:,2]>np.percentile(sh[:,2],50)]
    mx,my=np.median(good[:,0]),np.median(good[:,1])
    madx=np.median(np.abs(good[:,0]-mx)); mady=np.median(np.abs(good[:,1]-my))
    res[city]=dict(dx_px=round(float(mx),2),dy_px=round(float(my),2),
                   shift_m=round(float(np.hypot(mx,my)*10),1),
                   spread_px=round(float(1.4826*np.hypot(madx,mady)),2),n_tiles=int(len(good)))
    # checkerboard
    rgbv=np.dstack([stretch(rgb[...,i]) for i in range(3)]); sraw=stretch(vv,2,99); sv=np.dstack([sraw]*3)
    cb=np.zeros_like(rgbv); blk=96
    yy,xx=np.indices(g.shape); m=((yy//blk+xx//blk)%2==0)
    cb[m]=rgbv[m]; cb[~m]=sv[~m]
    cv2.imwrite(f'{OUT}/{city}_checkerboard.jpg',(cb[...,::-1]*255).astype(np.uint8),[cv2.IMWRITE_JPEG_QUALITY,88])
    print(city,res[city],flush=True)
json.dump(res,open(f'{OUT}/offsets.json','w'),indent=2)
