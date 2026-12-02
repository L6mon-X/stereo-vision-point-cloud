"""外接相机标定取景器。画面、检测结果及空格保存的帧一一对应。"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import time
import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk

BOARD = (9, 6)
FOLDER = Path(__file__).resolve().parent / '现场棋盘'

def inspect_eye(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCornersSB(gray, BOARD)
    if not ok:
        return None, '未找到完整 9×6 角点', False
    grid = corners.reshape(6,9,2)
    step = min(np.median(np.linalg.norm(np.diff(grid,axis=axis),axis=2)) for axis in (0,1))
    points = grid.reshape(-1,2)
    if step < 10 or np.any(points.min(0)<8) or np.any(points.max(0)>[631,471]):
        return points,'请放大棋盘或移离画面边缘',False
    ok, other = cv2.findChessboardCorners(gray, BOARD, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
    if not ok:
        return points,'角点复核失败，请静止或补光',False
    win = int(np.clip(step*0.36,3,13))
    other = cv2.cornerSubPix(gray,other,(win,win),(-1,-1),(3,50,0.01)).reshape(-1,2)
    error = min(np.percentile(np.linalg.norm(points-arr,axis=1),90) for arr in (other,other[::-1]))
    return points,f'54/54 角点　复核偏差 {error:.1f} px',error<=1.5

def inspect(frame):
    return [inspect_eye(im) for im in np.hsplit(frame,2)]

def signature(eyes):
    return eyes[0][0][[0,8,45,53]]

def novel(sig, history):
    return all(min(np.linalg.norm(sig-s,axis=1).mean() for s in (old,old[::-1]))>19 for old in history)

def main():
    import sys
    global FOLDER
    auto = "--new-focus" in sys.argv
    if auto:
        FOLDER=FOLDER.parent/("重新对焦_"+datetime.now().strftime("%Y%m%d_%H%M%S"))/"现场棋盘"
    root=tk.Tk()
    root.title('双目实时标定检查')
    width=min(1280,int(root.winfo_screenwidth()*.90))
    height=width*480//1280
    canvas=tk.Canvas(root,width=width,height=height,highlightthickness=0,bg='black')
    canvas.pack()
    canvas.create_text(width//2,height//2,text='正在检查已拍照片并连接相机…',fill='white',font=('Microsoft YaHei',18))
    message=tk.StringVar(value='空格拍摄当前显示的这一帧；Esc 关闭')
    ttk.Label(root,textvariable=message).pack()
    FOLDER.mkdir(parents=True,exist_ok=True)
    history=[]
    total=passed=0
    def record(eyes):
        nonlocal total,passed
        total+=1
        if eyes and all(e[2] for e in eyes):
            passed+=1
            sig=signature(eyes)
            if novel(sig,history):history.append(sig)
    for path in sorted(FOLDER.glob('*.png')):
        frame=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
        record(inspect(frame) if frame is not None and frame.shape[:2]==(480,1280) else None)
    cap=None
    retry_at=0
    pool=ThreadPoolExecutor(max_workers=1)
    shown=None
    future=None
    failures=0
    rendered=0
    logfile=Path(__file__).resolve().parent/'preview-state.txt'
    def log(value):
        logfile.write_text(datetime.now().isoformat(timespec='seconds')+' '+value,encoding='utf8')
    def acquire():
        nonlocal cap, retry_at, failures
        if cap is None:
            if time.monotonic()<retry_at:return None
            for backend in (cv2.CAP_DSHOW,cv2.CAP_MSMF):
                for index in (1,0,2):
                    candidate=cv2.VideoCapture(index,backend)
                    if not candidate.isOpened():
                        candidate.release()
                        continue
                    candidate.set(6,cv2.VideoWriter_fourcc(*'MJPG'))
                    candidate.set(3,1280)
                    candidate.set(4,480)
                    if (round(candidate.get(3)),round(candidate.get(4)))==(1280,480):
                        ok,frame=candidate.read()
                        if ok and frame.shape[:2]==(480,1280):
                            cap=candidate
                            failures=0
                            return frame
                    candidate.release()
            retry_at=time.monotonic()+2
            log('摄像头未提供双目拼接帧，正在重连')
            return None
        ok,frame=cap.read()
        if ok and frame.shape[:2]==(480,1280):
            failures=0
            return frame
        failures+=1
        if failures>=3:
            cap.release()
            cap=None
        return None
    def render():
        nonlocal rendered
        if shown is None:return
        frame,eyes=shown
        ok=all(e[2] for e in eyes)
        fresh=ok and novel(signature(eyes),history)
        title=('可用于标定 · 新姿态，按空格拍摄' if fresh else '角点可用 · 姿态重复，请移动或倾斜棋盘') if ok else '当前帧不宜用于标定 · 请看下方原因'
        checking=eyes[0][1]=='正在检测角点'
        if checking:title='双目实时画面 · 正在检查棋盘'
        color=('#176149' if fresh else '#805610') if ok else '#943c33'
        if checking:color='#234656'
        canvas.delete('all')
        rgb=cv2.cvtColor(cv2.resize(frame,(width,height)),cv2.COLOR_BGR2RGB)
        photo=ImageTk.PhotoImage(Image.fromarray(rgb))
        canvas.create_image(0,0,image=photo,anchor='nw');canvas.photo=photo
        scale=width/1280
        for i,(pts,label,good) in enumerate(eyes):
            if pts is not None:
                for x,y in pts:
                    x=(x+i*640)*scale;y=y*scale
                    canvas.create_oval(x-2,y-2,x+2,y+2,fill='#43fabb' if good else '#ffc857',outline='')
            left=i*width//2
            canvas.create_rectangle(left,height-34,left+width//2,height,fill='#19252b',outline='')
            canvas.create_text(left+10,height-18,anchor='w',text=('左镜头　','右镜头　')[i]+label,fill='white',font=('Microsoft YaHei',12))
        canvas.create_rectangle(0,0,width,45,fill=color,outline='')
        canvas.create_text(10,22,text=(title if checking else '最近检查：'+title),anchor='w',fill='white',font=('Microsoft YaHei',14,'bold'))
        canvas.create_text(width-10,22,text=f'已拍 {total} 对　可用 {passed} 对　不同姿态 {len(history)}',anchor='e',fill='white',font=('Microsoft YaHei',13))
        rendered+=1
        if rendered==1 or rendered%30==0:
            log(f'已绘制 {rendered} 帧；{title}；左右亮度标准差 '+str([round(float(np.std(a)),1) for a in np.hsplit(frame,2)]))
    def snap(*_):
        if auto:return
        if shown is None:return
        frame,_=shown
        eyes=inspect(frame)
        name=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.png'
        cv2.imencode('.png',frame)[1].tofile(FOLDER/name)
        record(eyes)
        message.set('刚拍这张：'+('角点检查通过' if all(e[2] for e in eyes) else '未通过，请按画面提示调整')+'　'+name)
        render()
    last_eyes=[(None,'正在检测角点',False)]*2
    next_check=0.0
    checked_frame=None
    calibration=None
    finished=False
    if auto:message.set("新对焦标定：自动采集 36 个不同姿态。请在中心、四角、不同距离间移动棋盘并倾斜。")
    def update():
        nonlocal shown,future,last_eyes,next_check,checked_frame,calibration,finished
        frame=acquire()
        if frame is None:
            if cap is None:
                shown=None
                last_eyes=[(None,'正在检测角点',False)]*2
                if future is not None:future.cancel()
                future=None
                canvas.delete('all')
                canvas.create_text(width//2,height//2,text='等待双目摄像头出帧，正在重新连接…',fill='white')
        else:
            if future is not None and future.done():
                try:last_eyes=future.result()
                except cv2.error:last_eyes=[(None,'检测失败，请保持棋盘静止',False)]*2
                if auto and len(history)<36 and all(e[2] for e in last_eyes) and novel(signature(last_eyes),history):
                    name=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.png'
                    cv2.imencode('.png',checked_frame)[1].tofile(FOLDER/name)
                    record(last_eyes)
                    message.set(f'已采 {len(history)}/36 个不同姿态，还差 {36-len(history)} 个。请换位置或倾角。')
                future=None
                next_check=time.monotonic()+0.20
            if future is None and time.monotonic()>=next_check:
                checked_frame=frame.copy()
                future=pool.submit(inspect,checked_frame)
            if auto and len(history)>=36 and not finished:
                if calibration is None:
                    from 已拍帧标定 import calibrate
                    calibration=pool.submit(calibrate,FOLDER,FOLDER.parent/'参数')
                    message.set('36 个姿态已采齐，正在标定并用留出图验证…')
                elif calibration.done():
                    try:
                        m=calibration.result()
                        message.set(f"新标定已计算：留出图垂直误差中位 {m['median_vertical_px']:.2f} px，P95 {m['p95_vertical_px']:.2f} px。")
                    except Exception as exc:
                        message.set('标定失败：'+str(exc))
                    finished=True
            shown=frame,last_eyes
            render()
        root.after(40,update)
    if not auto:ttk.Button(root,text='拍摄当前双目帧（空格）',command=snap).pack()
    root.bind('<space>',snap)
    root.bind('<Escape>',lambda event:root.destroy())
    root.attributes('-topmost',True)
    root.geometry('+20+40')
    pin=tk.BooleanVar(value=True)
    ttk.Checkbutton(root,text='保持预览置顶',variable=pin,command=lambda:root.attributes('-topmost',pin.get())).pack()
    root.after(1,update)
    try:root.mainloop()
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
        if cap is not None:cap.release()

if __name__=='__main__':
    main()
