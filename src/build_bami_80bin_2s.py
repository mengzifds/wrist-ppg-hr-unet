import glob,os,json
import numpy as np,torch
from scipy.io import loadmat
from scipy.signal import butter,lfilter,resample_poly
BAMI_ROOT='data/public_other_download/BAMI'; OUT='data/data_freq_bami_80bin_2s'
centers=35.0+2.5*np.arange(80); idx=centers-31.0
i0=np.floor(idx).astype(int); frac=(idx-i0).astype(np.float32)
i0c=np.clip(i0,0,199); i1c=np.clip(i0+1,0,199); valid=(idx>=0)&(idx<=199)
def to80(raw200):
 raw=np.maximum(raw200.astype(np.float32),0)
 a=raw[:,i0c,:]*(1-frac)[None,:,None]+raw[:,i1c,:]*frac[None,:,None]
 a[:,~valid,:]=0; return a
def bp(x,fs=25,lo=0.4,hi=4.0):
 b,a=butter(4,[lo/(fs/2),hi/(fs/2)],btype='band')
 return lfilter(b,a,x,axis=0)
def spec_windows(x25,T):
 # x25: (N,C) at25Hz; frame k = 8s window starting at 2k s (BP frame grid)
 C=x25.shape[1]; arr=np.zeros((T,1500,C),dtype=np.float32)
 for k in range(T):
  a=k*50; b=a+200
  if a>=len(x25): seg=np.zeros((200,C),np.float32)
  else:
   seg=x25[a:min(b,len(x25))]
   if len(seg)<200: seg=np.pad(seg,((0,200-len(seg)),(0,0)))
  arr[k,:200,:]=seg
 sp=np.abs(np.fft.rfft(arr,axis=1))[:,31:231,:] # T,200,C
 return sp

def load_bami(path,ds):
 d=loadmat(path)
 ppg=np.array(d['rawPPG'],dtype=np.float64).T  # (N,3)
 acc=np.array(d['rawAcc'],dtype=np.float64).T
 hr=np.array(d['bpm_ecg'],dtype=np.float64).flatten()
 if ds==2:
  length=int((len(ppg)-6*50)/(2*50)); length2=len(hr)*(2*50)+6*50
  hr=hr[-length:]; ppg=ppg[-length2:]; acc=acc[-length2:]
 else:
  length=int((len(ppg)-6*50)/(2*50)); hr=hr[-length:]
 # demean then bandpass 0.4-4 Hz, resample 50->25
 ppg=ppg-ppg.mean(0); acc=acc-acc.mean(0)
 ppg25=resample_poly(ppg,1,2,axis=0); acc25=resample_poly(acc,1,2,axis=0)
 ppg25=bp(ppg25); acc25=bp(acc25)
 T=len(hr)
 # spectra: 3 PPG channel spectra + 1 mean-ACC spectrum, aligned to BP frame grid
 sp_ppg=spec_windows(ppg25,T) # T,200,3
 sp_acc=spec_windows(acc25,T).mean(axis=-1,keepdims=True)
 raw=np.concatenate([sp_ppg,sp_acc],axis=-1)
 # motion per frame: std of acc magnitude in 8s window starting1s? use per-frame acc norm std over8s sliding hop2s
 mag=np.sqrt((acc25**2).sum(1)); win=200; hop=50
 mo=[]
 for k in range(T):
  a=k*hop; b=min(len(mag),a+win)
  if b-a<20: mo.append(mo[-1] if mo else 0.0)
  else: mo.append(float(mag[a:b].std()))
 mo=np.array(mo,np.float32).reshape(-1,1)
 fd=to80(raw).astype(np.float32)
 # session-wise per-channel normalization (like BP session normalization)
 for c in range(fd.shape[2]):
  mu=fd[:,:,c].mean(); sd=fd[:,:,c].std()+1e-6; fd[:,:,c]=(fd[:,:,c]-mu)/sd
 mo=((mo-mo.mean())/(mo.std()+1e-6)).astype(np.float32)
 hrn=(hr/100.0-1.0).astype(np.float32).reshape(-1,1)
 hq=np.clip(np.round(hr/2.5)*2.5,35.0,232.5).astype(np.float32)
 hqn=(hq/100.0-1.0).astype(np.float32).reshape(-1,1)
 return dict(fd=fd,motion=mo,hr=hrn,gt=hqn,hr_q=hqn,ar=hqn),hr
def main():
 folds={}
 for ds in (1,2):
  files=sorted(glob.glob(os.path.join(BAMI_ROOT,f'BAMI-{ds}','*.mat')))
  print('BAMI',ds,len(files),flush=True)
  for p in files:
   name=os.path.splitext(os.path.basename(p))[0]
   outd=os.path.join(OUT,f'bami{ds}'); os.makedirs(outd,exist_ok=True)
   d,hr=load_bami(p,ds); np.savez(os.path.join(outd,name+'.npz'),**d)
   print(name,d['fd'].shape,'hr',round(float(hr.mean()),1),flush=True)
  # LoSO fold dirs: symlink sessions
  allfiles=sorted(glob.glob(os.path.join(outd,'*.npz')))
  fl=[]
  for i,test in enumerate(allfiles):
   k=i; val=allfiles[(i+1)%len(allfiles)]
   base=os.path.join(OUT,f'bami{ds}_loso',f'fold{k}')
   for split,items in [('train',[f for f in allfiles if f not in (test,val)]),('val',[val]),('test',[test])]:
    dirp=os.path.join(base,split); os.makedirs(dirp,exist_ok=True)
    for old in glob.glob(dirp+'/*.npz'): os.remove(old)
    for f in items:
     os.symlink(os.path.abspath(f),os.path.join(dirp,os.path.basename(f)))
   fl.append({'fold':k,'test':[os.path.splitext(os.path.basename(test))[0]],'val':[os.path.splitext(os.path.basename(val))[0]],'subjects':[os.path.splitext(os.path.basename(f))[0] for f in allfiles]})
  json.dump(fl,open(os.path.join(OUT,f'bami{ds}_folds.json'),'w'),indent=2)
if __name__=='__main__': main()
