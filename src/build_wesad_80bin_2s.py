import glob,json,os
import numpy as np
from scipy.signal import butter,lfilter,find_peaks,resample_poly
from scipy.ndimage import uniform_filter1d
from .build_bami_80bin_2s import to80
ROOT='data/public_other_download/wesad_extract/WESAD'
OUT='data/data_freq_wesad_80bin_2s'
def bp(x,fs,lo=0.4,hi=4.0):
 b,a=butter(4,[lo/(fs/2),hi/(fs/2)],btype='band'); return lfilter(b,a,x,axis=0)
def spec_windows(x25,T):
 C=x25.shape[1]; arr=np.zeros((T,1500,C),dtype=np.float32)
 for k in range(T):
  a=k*50; b=a+200
  if a>=len(x25): seg=np.zeros((200,C),np.float32)
  else:
   seg=x25[a:min(b,len(x25))]
   if len(seg)<200: seg=np.pad(seg,((0,200-len(seg)),(0,0)))
  arr[k,:200,:]=seg
 return np.abs(np.fft.rfft(arr,axis=1))[:,31:231,:]
def ecg_hr_curve(ecg,fs=700):
 # Pan-Tompkins style energy detection
 b,a=butter(3,[5/(fs/2),15/(fs/2)],btype='band'); x=lfilter(b,a,ecg)
 diff=np.diff(x,prepend=x[0]); integ=uniform_filter1d(diff*diff,size=int(0.12*fs))
 peaks,_=find_peaks(integ,distance=int(0.32*fs),height=np.percentile(integ,90)*0.4)
 ref=[]
 for pk in peaks:
  a0=max(0,pk-35); a1=min(len(x),pk+35)
  ref.append(a0+int(np.argmax(np.abs(x[a0:a1]))))
 ref=np.array(sorted(set(ref)))
 if len(ref)<3: return np.array([0.0]),np.array([70.0])
 rr=np.diff(ref)/fs; tm=(ref[:-1]+ref[1:])/2/fs
 hr=60.0/np.maximum(rr,1e-3)
 good=(rr>0.37)&(rr<1.6)
 if good.sum()<10: return tm,np.clip(hr,40,160)
 return tm[good],hr[good]
def main():
 os.makedirs(os.path.join(OUT,'wesad'),exist_ok=True)
 subs=sorted([os.path.basename(p) for p in glob.glob(ROOT+'/S*')])
 for s in subs:
  p=os.path.join(ROOT,s,s+'.pkl')
  if not os.path.exists(p): continue
  d=np.load(p,allow_pickle=True,encoding='bytes')
  bvp=np.asarray(d[b'signal'][b'wrist'][b'BVP'],dtype=np.float32)
  acc=np.asarray(d[b'signal'][b'wrist'][b'ACC'],dtype=np.float32)
  ecg=np.asarray(d[b'signal'][b'chest'][b'ECG'],dtype=np.float32)[:,0]
  del d
  bvp=bvp-bvp.mean(0); acc=acc-acc.mean(0)
  bvp25=resample_poly(bvp,25,64,axis=0); acc25=resample_poly(acc,25,32,axis=0)
  # spectra aligned to BP 2 s frame grid (8s window starting at 2k s)
  T=(len(bvp25)-200)//50+1
  sp=bp(bvp25,25); sa=bp(acc25,25)
  sp_ppg=spec_windows(sp,T) # T,200,1
  sp_acc=spec_windows(sa,T).mean(axis=-1,keepdims=True) # T,200,1
  raw=np.concatenate([sp_ppg,sp_acc],axis=-1) # T,200,2
  fd=to80(raw).astype(np.float32)
  for c in range(fd.shape[2]):
   mu=fd[:,:,c].mean(); sd=fd[:,:,c].std()+1e-6; fd[:,:,c]=(fd[:,:,c]-mu)/sd
  # motion per frame: std of acc magnitude in same 8s window
  mag=np.sqrt((acc25**2).sum(1)); mo=[]
  for k in range(T):
   a=k*50; b=min(len(mag),a+200); mo.append(float(mag[a:b].std()) if b-a>=20 else (mo[-1] if mo else 0.0))
  mo=np.array(mo,np.float32).reshape(-1,1); mo=(mo-mo.mean())/(mo.std()+1e-6)
  # ECG HR per frame: mean over same8s window starting2k
  tm,hr=ecg_hr_curve(ecg,700)
  # interpolate instantaneous beat HR onto dense 25Hz time grid; average over each8s window
  dur=(T-1)*2+8; tt=np.arange(0,dur*25+1)/25.0
  hr_dense=np.interp(tt,tm,hr,left=hr[0],right=hr[-1])
  y=[]
  for k in range(T):
   seg=hr_dense[k*50:k*50+200]
   y.append(float(seg.mean()) if len(seg) else float(hr_dense[min(len(hr_dense)-1,k*50)]))
  y=np.array(y,np.float32)
  hrn=(y/100.0-1.0).astype(np.float32).reshape(-1,1)
  hq=np.clip(np.round(y/2.5)*2.5,35,232.5).astype(np.float32); hqn=(hq/100.0-1.0).astype(np.float32).reshape(-1,1)
  np.savez(os.path.join(OUT,'wesad',s+'.npz'),fd=fd,motion=mo,hr=hrn,gt=hqn,hr_q=hqn,ar=hqn)
  print(s,T,'hr med',round(float(np.median(y)),1),'range',round(float(y.min()),1),round(float(y.max()),1),flush=True)
 # LoSO folds
 files=sorted(glob.glob(os.path.join(OUT,'wesad','*.npz')))
 folds=[]
 for i,test in enumerate(files):
  val=files[(i+1)%len(files)]
  f={'fold':i,'test':[os.path.splitext(os.path.basename(test))[0]],
     'val':[os.path.splitext(os.path.basename(val))[0]],
     'subjects':[os.path.splitext(os.path.basename(f))[0] for f in files]}
  folds.append(f)
  base=os.path.join(OUT,'wesad_loso',f'fold{i}')
  for split,items in [('train',[f for f in files if f not in (test,val)]),('val',[val]),('test',[test])]:
   dp=os.path.join(base,split); os.makedirs(dp,exist_ok=True)
   for old in glob.glob(dp+'/*.npz'): os.remove(old)
   for f in items: os.symlink(os.path.abspath(f),os.path.join(dp,os.path.basename(f)))
 json.dump(folds,open(os.path.join(OUT,'wesad_folds.json'),'w'),indent=2)
if __name__=='__main__': main()
