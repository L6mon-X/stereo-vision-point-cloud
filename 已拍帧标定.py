from 实时预览 import FOLDER, inspect, signature, novel
from pathlib import Path
import numpy as np, cv2, json
def calibrate(folder,out):
    h=[]; pairs=[]
    for f in sorted(folder.glob('*.png'),key=lambda p:p.stat().st_mtime):
        eyes=inspect(cv2.imdecode(np.fromfile(f,np.uint8),1))
        if not all(e[2] for e in eyes) or not novel(signature(eyes),h):continue
        h.append(signature(eyes))
        a,b=[e[0] for e in eyes]
        if np.dot(a[-1]-a[0],b[-1]-b[0])<0:b=b[::-1].copy()
        pairs.append((a,b,f.name))
    mono=pairs[::3]; bi=pairs[1::3]; test=pairs[2::3]
    grid=np.zeros((54,3),np.float32);grid[:,:2]=np.mgrid[:9,:6].T.reshape(-1,2)*.024
    size=(640,480)
    ks=[]; mono_rms=[]
    for side in (0,1):
        err,k,d,*_=cv2.calibrateCamera([grid]*len(mono),[p[side] for p in mono],size,None,None)
        ks.extend([k,d]);mono_rms.append(err)
    err,k1,d1,k2,d2,r,t,*_=cv2.stereoCalibrate([grid]*len(bi),[p[0] for p in bi],[p[1] for p in bi],*ks,size,flags=cv2.CALIB_FIX_INTRINSIC)
    r1,r2,p1,p2,q,*_=cv2.stereoRectify(k1,d1,k2,d2,size,r,t,alpha=0)
    dy=[]
    for a,b,_ in test:
        l=cv2.undistortPoints(a,k1,d1,R=r1,P=p1).reshape(-1,2)
        rr=cv2.undistortPoints(b,k2,d2,R=r2,P=p2).reshape(-1,2)
        dy.extend(abs(l[:,1]-rr[:,1]))
    out.mkdir(exist_ok=True)
    np.savez(out/'标定.npz',k1=k1,d1=d1,k2=k2,d2=d2,r=r,t=t,r1=r1,r2=r2,p1=p1,p2=p2,q=q)
    metrics=dict(mono_rms=mono_rms,stereo_rms=err,baseline_mm=float(np.linalg.norm(t)*1000),median_vertical_px=float(np.median(dy)),p95_vertical_px=float(np.percentile(dy,95)))
    (out/'验证.json').write_text(json.dumps(dict(metrics=metrics,sets=[[p[2] for p in group] for group in (mono,bi,test)]),indent=2),encoding='utf8')
    print([len(group) for group in (mono,bi,test)],metrics)
    return metrics

if __name__=='__main__':
    calibrate(FOLDER,FOLDER.parent/'本机标定_9x6_24mm')
