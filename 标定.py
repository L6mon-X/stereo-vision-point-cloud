"""以课程数据标定，预留编号 011–015 作尺度复核。长度单位为米。"""
from pathlib import Path
import json
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE / '标定样例'
SIZE = (640, 480)
BOARD = (11, 8)
GRID = np.zeros((88, 3), np.float32)
GRID[:, :2] = np.mgrid[:11, :8].T.reshape(-1, 2) * 0.02

def read(path):
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)

def corners(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ok, points = cv2.findChessboardCorners(gray, BOARD)
    if ok:
        return cv2.cornerSubPix(gray, points, (5, 5), (-1, -1),
                                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 40, 0.001))

def calibrate():
    records, matrices = {}, []
    for side in ('left', 'right'):
        files = sorted((ROOT / (side + '_mono')).glob('*.jpg'))
        points = [p for f in files if (p := corners(read(f))) is not None]
        rms, k, d, _, _ = cv2.calibrateCamera([GRID]*len(points), points, SIZE, None, None)
        matrices.extend((k, d))
        records[side] = dict(count=len(points), rms=rms)
    left, right = [], []
    for i in range(11):
        a, b = [corners(read(ROOT/f'{s}_bi' / f'{s}_{i:03}.jpg')) for s in ('left','right')]
        if a is not None and b is not None:
            left.append(a)
            right.append(b)
    rms, k1,d1,k2,d2,r,t,_,_ = cv2.stereoCalibrate([GRID]*len(left), left, right, *matrices, SIZE, flags=cv2.CALIB_FIX_INTRINSIC)
    r1,r2,p1,p2,q,*_ = cv2.stereoRectify(k1,d1,k2,d2,SIZE,r,t,alpha=0)
    np.savez(HERE/'标定.npz',k1=k1,d1=d1,k2=k2,d2=d2,r=r,t=t,r1=r1,r2=r2,p1=p1,p2=p2,q=q)
    records.update(pairs=len(left), stereo_rms=rms, baseline_mm=float(np.linalg.norm(t)*1000))
    (HERE/'标定记录.json').write_text(json.dumps(records,indent=2),encoding='utf8')
    print(records)

if __name__ == '__main__':
    calibrate()

