"""双目点云演示，鼠标在左图选两点，按记录保存独立帧测量。"""
import csv
import queue
import threading
import time
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFont
from 重建测量 import Stereo, ply

ROOT = Path(__file__).resolve().parent
CAL = ROOT/'重新对焦_20261201_125315/参数/标定.npz'
OUTPUT = ROOT/'实时测量结果'
OUTPUT.mkdir(exist_ok=True)
CLOUDS = OUTPUT/'点云总文件夹'
CLOUDS.mkdir(exist_ok=True)
MASTER = OUTPUT/'全部测量记录.csv'
COLUMNS = ['采集时间','方法','真实长度mm','测量mm','误差mm','点1x','点1y','点2x','点2y','物体名称']

def prepare_records():
    if not MASTER.exists():
        rows=[]
        for source in sorted(OUTPUT.glob('*/测量记录.csv')):
            with source.open(encoding='utf-8-sig',newline='') as f:
                for row in csv.DictReader(f):
                    rows.append([row.get(key,'') for key in COLUMNS])
        with MASTER.open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(COLUMNS)
            writer.writerows(rows)
    records=[]
    with MASTER.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            records.append([row['采集时间'],row['方法'],float(row['真实长度mm']),
                            float(row['测量mm']),float(row['误差mm']),
                            row['点1x'],row['点1y'],row['点2x'],row['点2y'],
                            row.get('物体名称','')])
    return records


def point(xyz, valid, p):
    x,y=p
    x0,x1=max(0,x-2),min(640,x+3)
    y0,y1=max(0,y-2),min(480,y+3)
    values=xyz[y0:y1,x0:x1][valid[y0:y1,x0:x1]]
    return np.median(values,axis=0) if len(values)>=8 else None

def main():
    root=tk.Tk()
    root.title('双目实时点云与测量')
    status=tk.StringVar(value='正在连接双目相机…')
    metric=tk.StringVar(value='在左图点击两个测量点')
    reference=tk.StringVar(value='216')
    object_name=tk.StringVar(value='棋盘九格')
    mode=tk.StringVar(value='SGBM')
    controls=ttk.Frame(root)
    controls.pack(fill='x',padx=8,pady=5)
    ttk.Label(controls,text='匹配方法').pack(side='left')
    selector=ttk.Combobox(controls,textvariable=mode,values=['SGBM','IGEV++'],state='readonly',width=10)
    selector.pack(side='left',padx=5)
    ttk.Label(controls,text='物体名称').pack(side='left')
    ttk.Entry(controls,textvariable=object_name,width=18).pack(side='left',padx=5)
    ttk.Label(controls,text='真实长度 mm').pack(side='left')
    ttk.Entry(controls,textvariable=reference,width=9).pack(side='left',padx=5)
    canvas=tk.Canvas(root,width=1280,height=480,bg='black')
    canvas.pack()
    ttk.Label(root,textvariable=metric,font=('Microsoft YaHei',14)).pack()
    ttk.Label(root,textvariable=status).pack()
    controls2=ttk.Frame(root)
    controls2.pack(pady=6)
    selected=[]
    view={'yaw':0.0,'pitch':0.0,'zoom':1.0,'drag':None,'center':None,'scale':None}
    current=None
    frozen=False
    results=[]
    counter=0
    records=prepare_records()
    inbox=queue.Queue(maxsize=1)
    stop=threading.Event()
    session=OUTPUT/datetime.now().strftime('%Y%m%d_%H%M%S')
    session.mkdir()

    def worker():
        cap=None
        try:
            engine=Stereo(CAL)
            neural=None
            cap=cv2.VideoCapture(1,cv2.CAP_DSHOW)
            cap.set(6,cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(3,1280)
            cap.set(4,480)
            while not stop.is_set():
                ok,frame=cap.read()
                if not ok or frame.shape[:2]!=(480,1280):
                    raise RuntimeError('无法读取 1280×480 双目帧')
                method=mode_requested[0]
                if method=='IGEV++' and neural is None:
                    from IGEV推理 import IGEV
                    neural=IGEV(CAL)
                start=time.perf_counter()
                result=(neural.process(np.hsplit(frame,2)) if method=='IGEV++'
                        else engine.process(np.hsplit(frame,2),True))
                item=(result,method,time.perf_counter()-start,time.time(),frame.copy())
                if inbox.full():
                    try:inbox.get_nowait()
                    except queue.Empty:pass
                inbox.put_nowait(item)
        except Exception as exc:
            inbox.put(('error',str(exc)))
        finally:
            if cap is not None:cap.release()
    mode_requested=['SGBM']
    def change(_=None):
        mode_requested[0]=mode.get()
        status.set('正在切换算法，请等待新结果')
    selector.bind('<<ComboboxSelected>>',change)

    def click(event):
        if event.x>=640 or event.y>=480:return
        if len(selected)==2:selected.clear()
        selected.append((event.x,event.y))
        show()
    def press(event):
        if event.x>=640:
            view['drag']=(event.x,event.y)
        else:
            click(event)
    def drag(event):
        if view['drag'] is None:return
        x,y=view['drag']
        view['yaw']+=(event.x-x)*0.008
        view['pitch']=float(np.clip(view['pitch']+(event.y-y)*0.008,-1.5,1.5))
        view['drag']=(event.x,event.y)
        show()
    def release(event):
        view['drag']=None
    def wheel(event):
        if event.x<640:return
        view['zoom']=float(np.clip(view['zoom']*(1.15 if event.delta>0 else 1/1.15),.2,8))
        show()
    def reset_view():
        view.update(yaw=0.0,pitch=0.0,zoom=1.0,center=None,scale=None)
        show()
    canvas.bind('<Button-1>',press)
    canvas.bind('<B1-Motion>',drag)
    canvas.bind('<ButtonRelease-1>',release)
    canvas.bind('<MouseWheel>',wheel)

    def show():
        if current is None:return
        (images,disp,xyz,valid),method,elapsed,stamp,raw=current
        left=images[0].copy()
        for i,p in enumerate(selected):
            cv2.circle(left,p,5,(0,40,255),-1)
            cv2.putText(left,str(i+1),(p[0]+8,p[1]-8),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,30,255),2)
        if len(selected)==2:cv2.line(left,*selected,(0,200,255),2)
        cloud=np.full((480,640,3),20,np.uint8)
        yy,xx=np.indices(valid.shape)
        mask=valid & (xx%3==0) & (yy%3==0)
        points=xyz[mask]
        colors=images[0][mask]
        if len(points)>20:
            # Robust quantiles suppress isolated depth outliers while keeping the bulk visible.
            low,high=np.percentile(points,[2,98],axis=0)
            target=(low+high)/2
            extent=max(float(np.linalg.norm(high-low)),0.05)
            if view['center'] is None:
                view['center']=target
                view['scale']=extent
            elif not frozen and view['drag'] is None:
                view['center']=.85*view['center']+.15*target
                view['scale']=.85*view['scale']+.15*extent
            centered=points-view['center']
            cy,sy=np.cos(view['yaw']),np.sin(view['yaw'])
            cp,sp=np.cos(view['pitch']),np.sin(view['pitch'])
            x=centered[:,0]*cy+centered[:,2]*sy
            z=centered[:,2]*cy-centered[:,0]*sy
            y=centered[:,1]*cp-z*sp
            depth=centered[:,1]*sp+z*cp
            scale=410/view['scale']*view['zoom']
            u=np.rint(320+scale*x).astype(int)
            v=np.rint(240+scale*y).astype(int)
            inside=(u>=0)&(u<640)&(v>=0)&(v<480)
            order=np.argsort(depth[inside])[::-1]
            cloud[v[inside][order],u[inside][order]]=colors[inside][order]
            cloud=cv2.dilate(cloud,np.ones((2,2),np.uint8))
        joined=np.hstack([left,cloud])
        photo=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(joined,cv2.COLOR_BGR2RGB)))
        canvas.delete('frame')
        canvas.create_image(0,0,image=photo,anchor='nw',tags='frame')
        canvas.image=photo
        canvas.delete('labels')
        canvas.create_text(10,10,text='校正左图：点击两个测量点',anchor='nw',fill='white',font=('Microsoft YaHei',12),tags='labels')
        canvas.create_text(650,10,text='点云：拖动旋转，滚轮缩放',anchor='nw',fill='white',font=('Microsoft YaHei',12),tags='labels')
        canvas.tag_lower('frame')
        a=b=None
        if len(selected)==2:
            a=point(xyz,valid,selected[0])
            b=point(xyz,valid,selected[1])
        if a is not None and b is not None:
            distance=float(np.linalg.norm(a-b)*1000)
            metric.set(f'两点距离 {distance:.2f} mm    点1深度 {a[2]*1000:.1f} mm    点2深度 {b[2]*1000:.1f} mm')
        elif len(selected)==2:metric.set('所选区域有效点不足，请重新选点')
        status.set(f'{method} 计算 {elapsed:.2f} 秒/帧  ｜  '+('画面已冻结' if frozen else '实时更新')+f'  ｜  已记录 {len(records)} 次')

    def record():
        if current is None or len(selected)!=2:return
        (images,disp,xyz,valid),method,elapsed,stamp,raw=current
        a,b=(point(xyz,valid,p) for p in selected)
        if a is None or b is None:
            metric.set('所选区域有效点不足，未记录')
            return
        name=object_name.get().strip()
        if not name:
            metric.set('请输入物体名称')
            return
        try:truth=float(reference.get())
        except ValueError:
            metric.set('请输入数字形式的真实长度')
            return
        if not np.isfinite(truth) or truth <= 0:
            metric.set('真实长度必须为大于零的数字')
            return
        if records and records[-1][0]==datetime.fromtimestamp(stamp).isoformat(timespec='milliseconds'):
            metric.set('该帧已记录，请继续采集新帧')
            return
        value=float(np.linalg.norm(a-b)*1000)
        row=[datetime.fromtimestamp(stamp).isoformat(timespec='milliseconds'),method,truth,value,value-truth,*selected[0],*selected[1],name]
        try:
            with MASTER.open('a',newline='',encoding='utf-8-sig') as f:
                csv.writer(f).writerow(row)
        except OSError as exc:
            metric.set('记录保存失败：'+str(exc))
            return
        records.append(row)
        chart_records=[r for r in records if r[1]==method and r[2]==truth and r[9]==name]
        errors=np.array([r[4] for r in chart_records])
        chart=Image.new('RGB',(800,400),'white')
        draw=ImageDraw.Draw(chart)
        font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
        low=min(0,float(errors.min()))-1
        high=max(0,float(errors.max()))+1
        def pos(i,e):
            return (80+i*650/max(1,len(errors)-1),330-(e-low)*260/(high-low))
        for y in np.linspace(low,high,5):
            sy=pos(0,y)[1]
            draw.line((80,sy,730,sy),fill='#dddddd')
            draw.text((5,sy-10),f'{y:.1f}',fill='black',font=font)
        draw.text((15,10),f'{name}　{method}　真实长度 {truth:g} mm　误差（mm）',fill='black',font=font)
        coords=[pos(i,e) for i,e in enumerate(errors)]
        if len(coords)>1:draw.line(coords,fill='#145f99',width=3)
        for x,y in coords:draw.ellipse((x-4,y-4,x+4,y+4),fill='#145f99')
        draw.text((260,365),'测量次数',fill='black',font=font)
        import hashlib
        group_id=hashlib.sha256(f'{name}|{method}|{truth}'.encode('utf8')).hexdigest()[:10]
        chart.save(session/f'误差曲线_{group_id}.png')
        if len(records)>1:
            vals=np.array([r[3] for r in records if r[1]==method and r[2]==truth and r[9]==name])
            if len(vals)<2:return
            metric.set(f'已记录 {len(vals)} 次  均值 {vals.mean():.2f} mm  平均绝对误差 {np.mean(np.abs(vals-truth)):.2f} mm  标准差 {vals.std(ddof=1):.2f} mm')
    def export():
        if current is None:return
        images,disp,xyz,valid=current[0]
        method=current[1]
        raw=current[4]
        folder=CLOUDS/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+method.replace('+','p'))
        try:
            folder.mkdir()
            cv2.imencode('.png',raw)[1].tofile(folder/'原始双目图.png')
            cv2.imencode('.png',images[0])[1].tofile(folder/'校正左图.png')
            ply(folder/'现场点云.ply',xyz,images[0],valid)
        except (OSError,cv2.error) as exc:
            metric.set('点云保存失败：'+str(exc))
            return
        metric.set('点云和对应图像已保存到 '+str(folder))
    def freeze():
        nonlocal frozen
        frozen=not frozen
        show()
    ttk.Button(controls2,text='冻结 / 继续',command=freeze).pack(side='left',padx=5)
    ttk.Button(controls2,text='记录本帧测量',command=record).pack(side='left',padx=5)
    ttk.Button(controls2,text='保存点云 PLY',command=export).pack(side='left',padx=5)
    ttk.Button(controls2,text='重置点云视角',command=reset_view).pack(side='left',padx=5)
    ttk.Button(controls2,text='清除选点',command=lambda:(selected.clear(),show())).pack(side='left',padx=5)
    def update():
        nonlocal current
        try:
            item=inbox.get_nowait()
            if item[0]=='error':
                status.set('摄像头或推理失败：'+item[1])
            elif not frozen:
                current=item
                show()
        except queue.Empty:pass
        root.after(50,update)
    def close():
        stop.set()
        root.destroy()
    root.protocol('WM_DELETE_WINDOW',close)
    thread=threading.Thread(target=worker,daemon=True)
    thread.start()
    root.after(50,update)
    root.mainloop()

if __name__=='__main__':main()
