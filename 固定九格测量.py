"""对固定棋盘顶行九格作点云测量。参数依次为采集目录和本轮标定 NPZ。"""
import argparse
from time import perf_counter
import csv
from pathlib import Path
import cv2
import numpy as np
from 重建测量 import Stereo, read, save, outputs

def endpoints(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    ok,pts=cv2.findChessboardCornersSB(gray,(9,6))
    if not ok:raise ValueError('未检出 9×6 内角点')
    grid=pts.reshape(6,9,2)
    if grid[0,:,1].mean()>grid[-1,:,1].mean():grid=grid[::-1]
    if grid[:,0,0].mean()>grid[:,-1,0].mean():grid=grid[:,::-1]
    unit=np.mgrid[:9,:6].T.reshape(-1,2).astype(np.float32)
    h,_=cv2.findHomography(unit,grid.reshape(-1,2))
    # 顶排第一个黑格左上角、第五个黑格右上角。投影仅作亚像素搜索初值。
    guess=cv2.perspectiveTransform(np.float32([[[-1,-1],[8,-1]]]),h).reshape(2,2)
    refined=cv2.cornerSubPix(gray,guess.copy(),(5,5),(-1,-1),(3,50,.001)).reshape(2,2)
    if np.max(np.linalg.norm(refined-guess,axis=1))>5:raise ValueError('实测端点离开局部搜索区域')
    for corner,sign in zip(refined,(1,-1)):
        x,y=np.rint(corner).astype(int)
        if int(gray[y-4,x+sign*4])-int(gray[y+4,x+sign*4])<40:raise ValueError('顶排黑格边缘对比不足')
    return refined

def length(q,p,d):
    a=np.column_stack((p,d,np.ones(2)))@q.T
    xyz=a[:,:3]/a[:,3:]
    return np.linalg.norm(xyz[1]-xyz[0])*1000

def measure_nine(q,left,d,valid):
    local=[]
    for x,y in np.rint(left).astype(int):
        area=np.s_[y-2:y+3,x-2:x+3]
        values=d[area][valid[area]]
        local.append(np.median(values) if len(values)>=13 else np.nan)
    value=length(q,left,local)
    return value,local

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('calibration',type=Path)
    parser.add_argument('--native',action='store_true')
    parser.add_argument('--igev',action='store_true')
    parser.add_argument('--sgbm',action='store_true')
    args=parser.parse_args()
    if args.igev:
        from IGEV推理 import IGEV
        engine=IGEV(args.calibration)
    else:
        engine=Stereo(args.calibration,Path(__file__).with_name("hitnet_middlebury_640.onnx")) if args.native else Stereo(args.calibration)
    rows=[]
    for i,f in enumerate(sorted(args.folder.glob('raw_*.png'))):
        raw=np.hsplit(read(f),2)
        for baseline in ((True,) if args.sgbm else (False,) if args.native or args.igev else (False,True)):
            method='SGBM' if baseline else 'HITNet'
            if args.native:method='HITNet640'
            if args.igev:method='IGEV++'
            started=perf_counter()
            res=engine.process(raw,baseline)
            elapsed=perf_counter()-started
            images,d,xyz,valid=res
            left,right=map(endpoints,images)
            value,local=measure_nine(engine.q,left,d,valid)
            sparse=length(engine.q,left,left[:,0]-right[:,0])
            rows.append([f.name,method,value,value-216,sparse,np.max(abs(left[:,1]-right[:,1])),*left.ravel(),*local,elapsed])
            if args.igev:
                print(f.name,round(value,3),'mm',flush=True)
                np.save(args.folder/(f.stem+'_IGEV_disp.npy'),d)
            if i==0:
                outputs(args.folder,method,res)
                if not baseline:
                    im=images[0].copy()
                    a,b=np.rint(left).astype(int)
                    cv2.line(im,a,b,(0,155,255),2)
                    for pt in (a,b):cv2.circle(im,pt,4,(10,30,230),-1)
                    save(args.folder/'九格端点.png',im)
    with (args.folder/('九格测量_SGBM.csv' if args.sgbm else '九格测量_IGEV.csv' if args.igev else '九格测量_原分辨率.csv' if args.native else '九格测量.csv')).open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['frame','method','length_mm','error_mm','corner_stereo_mm','max_vertical_px','ax','ay','bx','by','disp_a','disp_b','process_s'])
        writer.writerows(rows)
    for mode in sorted({r[1] for r in rows}):
        v=np.array([r[2] for r in rows if r[1]==mode])
        print(mode,v, 'mean/MAE/SD',np.nanmean(v),np.nanmean(abs(v-216)),np.nanstd(v,ddof=1))
    print('stereo corners',[round(r[4],2) for r in rows[::2]])
if __name__=='__main__':main()



