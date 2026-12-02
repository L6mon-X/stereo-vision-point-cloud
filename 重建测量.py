"""运行 python 重建测量.py 重放实验。--camera 1 --frames 30 可现场连续重建。"""
import argparse
import csv
import time
from datetime import datetime
import cv2
import numpy as np
import onnxruntime as ort
from 标定 import HERE, ROOT, SIZE, read, corners

def save(path, image):
    cv2.imencode('.png', image)[1].tofile(path)

def ply(path, xyz, image, valid):
    dtype = [('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1')]
    a = np.empty(valid.sum(),dtype)
    for key, values in zip(a.dtype.names, [*xyz[valid].T, *image[valid][:,::-1].T]):
        a[key] = values
    with path.open('wb') as f:
        header = ['ply','format binary_little_endian 1.0','comment coordinates in metres',f'element vertex {len(a)}']
        header += ['property float '+k for k in ('x','y','z')] + ['property uchar '+k for k in ('red','green','blue')]
        f.write(('\n'.join(header)+'\nend_header\n').encode())
        a.tofile(f)

class Stereo:
    def __init__(self, calibration=HERE/"标定.npz", model=HERE/"hitnet.onnx"):
        cal = np.load(calibration)
        self.q = cal['q']
        self.maps = [cv2.initUndistortRectifyMap(*[cal[k+str(i)] for k in ('k','d','r','p')], SIZE, cv2.CV_32FC1) for i in (1,2)]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.net = ort.InferenceSession(str(model),opts,providers=['CPUExecutionProvider'])
        self.matcher = cv2.StereoSGBM_create(0,128,5,8*25,32*25,1,31,8,60,2)

    def process(self, raw, baseline=False):
        images = [cv2.remap(im,*maps,cv2.INTER_LINEAR) for im,maps in zip(raw,self.maps)]
        if baseline:
            gray = [cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in images]
            disparity = self.matcher.compute(*gray).astype(np.float32)/16
        else:
            _,_,h,w = self.net.get_inputs()[0].shape
            rgb = [cv2.resize(im,(w,h))[:,:,::-1] for im in images]
            tensor = np.concatenate(rgb,axis=2).transpose(2,0,1)[None].astype(np.float32)/255
            d = self.net.run(['reference_output_disparity'],{'input':tensor})[0].squeeze()
            disparity = cv2.resize(d,SIZE)*(SIZE[0]/w)
        xyz = cv2.reprojectImageTo3D(disparity,self.q)
        valid = (disparity>1) & (np.arange(SIZE[0])[None,:]>=disparity) & np.isfinite(xyz).all(2) & (xyz[:,:,2]>0) & (xyz[:,:,2]<5)
        return images,disparity,xyz,valid

def measure(result,board=(11,8),span=None):
    images,d,xyz,valid = result
    gray = cv2.cvtColor(images[0],cv2.COLOR_BGR2GRAY)
    ok, c = cv2.findChessboardCorners(gray,board)
    if ok:
        c = cv2.cornerSubPix(gray,c,(5,5),(-1,-1),(3,40,0.001))
    if c is None:
        return None
    # 第一行第 1、11 个内角点，取各自邻域的视差中值
    pts = []
    span = board[0]-1 if span is None else span
    if not 1 <= span < board[0]:
        raise ValueError('测量跨度需要落在同一行可见内角点范围内')
    for x,y in c.reshape(-1,2)[[0,span]]:
        u,v = np.rint([x,y]).astype(int)
        area = np.s_[v-2:v+3,u-2:u+3]
        local = xyz[area][valid[area]]
        if len(local)<13:
            return None
        pts.append(np.median(local,axis=0))
    return float(np.linalg.norm(pts[1]-pts[0])*1000)

def metrics(images):
    sift = cv2.SIFT_create()
    a,b = [sift.detectAndCompute(im,None) for im in images]
    if a[1] is None or b[1] is None:
        return 0,None
    pairs = [m for m,n in cv2.BFMatcher().knnMatch(a[1],b[1],k=2) if m.distance<0.72*n.distance]
    if len(pairs)<8:
        return 0,None
    x = np.float32([a[0][m.queryIdx].pt for m in pairs])
    y = np.float32([b[0][m.trainIdx].pt for m in pairs])
    _, mask = cv2.findFundamentalMat(x,y,cv2.FM_RANSAC,1,0.99)
    if mask is None or not mask.any():
        return 0,None
    return int(mask.sum()),float(np.median(abs(x[:,1]-y[:,1])[mask.ravel()>0]))

def outputs(folder,key,result):
    images,disp,xyz,valid = result
    ply(folder/(key+'.ply'),xyz,images[0],valid)
    np.save(folder/(key+'_disp.npy'),disp)
    view = cv2.applyColorMap(np.uint8(np.clip(disp,0,128)*255/128),cv2.COLORMAP_TURBO)
    view[~valid] = 0
    save(folder/(key+'_disparity.png'),view)
    rect = np.hstack(images)
    rect[40::60] = (20,220,30)
    save(folder/(key+'_rectified.png'),rect)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera',type=int)
    parser.add_argument('--frames',type=int,default=10)
    parser.add_argument('--calibration',default=HERE/'标定.npz')
    parser.add_argument('--board',nargs=2,type=int,default=(11,8),metavar=('COLS','ROWS'))
    parser.add_argument('--reference-mm',type=float,help='用尺独立测量的端点间距')
    parser.add_argument('--span',type=int,help='同一行两内角点间隔的格数')
    parser.add_argument("--igev",action="store_true")
    args=parser.parse_args()
    if args.igev:
        from IGEV推理 import IGEV
        engine=IGEV(args.calibration)
    else:
        engine=Stereo(args.calibration)
    folder=HERE/'结果'
    folder.mkdir(exist_ok=True)
    if args.camera is not None:
        folder=HERE/datetime.now().strftime('采集_%Y%m%d_%H%M%S')
        folder.mkdir()
        cap=cv2.VideoCapture(args.camera,cv2.CAP_DSHOW)
        readings=[]
        try:
            cap.set(6,cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(3,1280)
            cap.set(4,480)
            for i in range(args.frames):
                start=time.perf_counter()
                ok,frame=cap.read()
                if not ok or frame.shape[:2]!=(480,1280):
                    raise RuntimeError('需要 1280×480 的双目拼接帧')
                result=engine.process(np.hsplit(frame,2))
                if args.igev and tuple(args.board)==(9,6) and args.span==9:
                    from 固定九格测量 import endpoints,measure_nine
                    try:
                        left=endpoints(result[0][0])
                        length,_=measure_nine(engine.q,left,result[1],result[3])
                        if not np.isfinite(length):length=None
                    except ValueError:
                        length=None
                else:
                    length=measure(result,tuple(args.board),args.span)
                elapsed=time.perf_counter()-start
                error=length-args.reference_mm if length is not None and args.reference_mm is not None else None
                readings.append([i,length,args.reference_mm,error,elapsed])
                print(i,round(elapsed,3),'s',length,'mm',flush=True)
                save(folder/f'{i:03}_raw.png',frame)
                outputs(folder,f'{i:03}',result)
        finally:
            cap.release()
            with (folder/'现场测量.csv').open('w',newline='',encoding='utf-8-sig') as f:
                writer=csv.writer(f)
                writer.writerow(['frame','length_mm','reference_mm','error_mm','compute_and_measure_s'])
                writer.writerows(readings)
            values=[r[1] for r in readings if r[1] is not None]
            if len(values)>1:
                print('n',len(values),'mean mm',np.mean(values),'sample SD mm',np.std(values,ddof=1))
                if args.reference_mm is not None:
                    print('MAE mm',np.mean(np.abs(np.array(values)-args.reference_mm)))
        return
    rows=[]
    tests=[(f'board_{i:03}',[read(ROOT/f'{s}_bi'/f'{s}_{i:03}.jpg') for s in ('left','right')]) for i in range(11,16)]
    tests.extend((p.stem,np.hsplit(read(p),2)) for p in sorted((HERE/'现场').glob('*.png')))
    for key,raw in tests:
        for method in ('HITNet','SGBM'):
            start=time.perf_counter()
            result=engine.process(raw,method=='SGBM')
            elapsed=time.perf_counter()-start
            n,dy=metrics(result[0])
            length=measure(result)
            rows.append([key,method,length,n,dy,int(result[3].sum()),elapsed])
            if key in ('board_011','camera1_21'):
                outputs(folder,key+'_'+method,result)
    with (folder/'测量.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        writer.writerow(['frame','method','length_mm','feature_inliers','median_vertical_px','valid_points','compute_s'])
        writer.writerows(rows)

if __name__=='__main__':
    main()







