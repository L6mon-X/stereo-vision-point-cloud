"""采集不同姿态的棋盘。示例：python 现场标定.py --cols 11 --rows 8 --pitch 23.5 --camera 1
pitch 单位 mm，应优先使用跨多格实测值除以格数。程序保留原始帧并能断点继续。
"""
import argparse
import time
from pathlib import Path
import cv2
import numpy as np
from 标定 import HERE, SIZE, read
from 重建测量 import save

def detect(im,board):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    ok,pts=cv2.findChessboardCornersSB(gray,board)
    return pts.reshape(-1,2) if ok else None

def feature(points, board):
    cols,rows=board
    return np.array([points[0],points[cols-1],points[-cols],points[-1]])

def unique(signature,history):
    return all(min(np.linalg.norm(signature-old,axis=1).mean(),
                   np.linalg.norm(signature-old[::-1],axis=1).mean())>19 for old in history)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('cols','rows'): ap.add_argument('--'+name,type=int,required=True)
    ap.add_argument('--pitch',type=float,required=True)
    ap.add_argument('--camera',type=int,default=1)
    ap.add_argument('--timeout',type=int,default=90)
    args=ap.parse_args()
    board=(args.cols,args.rows)
    grid=np.zeros((np.prod(board),3),np.float32)
    grid[:,:2]=np.mgrid[:args.cols,:args.rows].T.reshape(-1,2)*args.pitch/1000
    folder=HERE/f'本机标定_{args.cols}x{args.rows}_{args.pitch:g}mm'
    folder.mkdir(exist_ok=True)
    cap=cv2.VideoCapture(args.camera,cv2.CAP_DSHOW)
    cap.set(6,cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(3,1280)
    cap.set(4,480)
    try:
        matrices=[]
        for stage in ('内参','外参'):
            left,right,history=[],[],[]
            for path in sorted(folder.glob(stage+'*.png')):
                a,b=[detect(im,board) for im in np.hsplit(read(path),2)]
                if a is not None and b is not None:
                    left.append(a);right.append(b);history.append(feature(a,board))
            end=time.monotonic()+args.timeout
            while len(left)<12 and time.monotonic()<end:
                ok,frame=cap.read()
                if not ok or frame.shape[:2]!=(480,1280):
                    raise RuntimeError('未获得 1280×480 拼接帧')
                a,b=[detect(im,board) for im in np.hsplit(frame,2)]
                if a is None or b is None: continue
                signature=feature(a,board)
                if not unique(signature,history): continue
                # 中心对称棋盘在两幅图的起始角点可能相反
                if np.dot(a[-1]-a[0],b[-1]-b[0])<0: b=b[::-1].copy()
                left.append(a);right.append(b);history.append(signature)
                save(folder/f'{stage}{len(left):03}.png',frame)
                print(stage,len(left),'/12',flush=True)
            if len(left)<12:
                print('已保存进度，请将整板依次移向画面四角并倾斜，再运行本命令。')
                return
            if stage=='内参':
                for pts in (left,right):
                    err,k,d,*_=cv2.calibrateCamera([grid]*len(pts),pts,SIZE,None,None)
                    print('mono RMS',err,flush=True);matrices.extend([k,d])
            else:
                for i,(a,b) in enumerate(zip(left,right)):
                    if np.dot(a[-1]-a[0],b[-1]-b[0])<0: right[i]=b[::-1].copy()
                err,k1,d1,k2,d2,r,t,*_=cv2.stereoCalibrate([grid]*len(left),left,right,*matrices,SIZE,flags=cv2.CALIB_FIX_INTRINSIC)
                r1,r2,p1,p2,q,*_=cv2.stereoRectify(k1,d1,k2,d2,SIZE,r,t,alpha=0)
                np.savez(folder/'标定.npz',k1=k1,d1=d1,k2=k2,d2=d2,r=r,t=t,r1=r1,r2=r2,p1=p1,p2=p2,q=q)
                print('stereo RMS',err,'baseline mm',np.linalg.norm(t)*1000,flush=True)
    finally:
        cap.release()

if __name__=='__main__':
    main()

