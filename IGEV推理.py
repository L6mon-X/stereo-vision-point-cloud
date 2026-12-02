"""标准 IGEV++ 的本机推理适配，输入为本机校正后的 RGB 对，输出原分辨率视差。"""
from pathlib import Path
import sys
from types import SimpleNamespace
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/'IGEV-plusplus'
sys.path.insert(0,str(SOURCE))
from core.igev_stereo import IGEVStereo
from core.utils.utils import InputPadder

class IGEV:
    def __init__(self, calibration):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch.set_num_threads(6)
        args = SimpleNamespace(hidden_dims=[128]*3,corr_levels=2,corr_radius=4,
                               n_downsample=2,n_gru_layers=3,max_disp=768,
                               s_disp_range=48,m_disp_range=96,l_disp_range=192,
                               s_disp_interval=1,m_disp_interval=2,l_disp_interval=4,
                               mixed_precision=False,precision_dtype='float32')
        self.net = IGEVStereo(args)
        weights = torch.load(SOURCE/'middlebury.pth',map_location='cpu',weights_only=True)
        self.net.load_state_dict({k.removeprefix('module.'):v for k,v in weights.items()},strict=True)
        self.net.to(self.device).eval()
        with np.load(calibration) as cal:
            self.q=cal['q']
            self.maps=[cv2.initUndistortRectifyMap(*[cal[k+str(i)] for k in ('k','d','r','p')],(640,480),cv2.CV_32FC1) for i in (1,2)]
        print('IGEV++ device:',self.device,flush=True)

    @torch.inference_mode()
    def process(self, raw, baseline=False):
        images=[cv2.remap(im,*maps,cv2.INTER_LINEAR) for im,maps in zip(raw,self.maps)]
        pair=[torch.from_numpy(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).permute(2,0,1)[None].float().to(self.device) for im in images]
        padder=InputPadder(pair[0].shape,divis_by=32)
        left,right=padder.pad(*pair)
        d=padder.unpad(self.net(left,right,iters=16,test_mode=True)).squeeze().cpu().numpy()
        xyz=cv2.reprojectImageTo3D(d,self.q)
        valid=(d>1)&(np.arange(d.shape[1])[None,:]>=d)&np.isfinite(xyz).all(2)&(xyz[:,:,2]>0)&(xyz[:,:,2]<5)
        return images,d,xyz,valid
