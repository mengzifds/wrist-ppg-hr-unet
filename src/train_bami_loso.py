"""LoSO training for BAMI1/BAMI2 80-bin 2s limited-lookahead U-Net."""
import argparse,csv,glob,json,os,random,time
import numpy as np,torch
from .freq_tf_unet import FreqUNet
from .freq_hmm import fit_transition_prior,decode_sum_product,decode_viterbi,bin_values
DATA_ROOT='data/data_freq_bami_80bin_2s'
def win_mae(pred,true):
 T=min(len(pred),len(true)); return float(np.mean(np.abs(pred[:T]-true[:T])))
def soft_loss(logits,y_bpm,grid,sigma=2.5,l1w=0.2):
 q=torch.exp(-0.5*((y_bpm.unsqueeze(-1)-grid.view(1,1,-1))/sigma)**2)
 q=q/q.sum(-1,keepdim=True).clamp_min(1e-12)
 logp=torch.log_softmax(logits,-1); ce=-(q*logp).sum(-1).mean()
 prob=torch.softmax(logits,-1); pred=(prob*grid.view(1,1,-1)).sum(-1)
 return ce+l1w*(pred-y_bpm).abs().mean()

def _interp_time(arr, coords):
    L = arr.shape[0]
    coords = np.clip(coords, 0, L - 1).astype(np.float32)
    i0 = np.floor(coords).astype(np.int64)
    i1 = np.minimum(i0 + 1, L - 1)
    w = (coords - i0).astype(np.float32)
    w = w.reshape((len(coords),) + (1,) * (arr.ndim - 1))
    return arr[i0] * (1.0 - w) + arr[i1] * w


def _interp_freq(fd, coords):
    F = fd.shape[1]
    coords = coords.astype(np.float32)
    valid = (coords >= 0) & (coords <= F - 1)
    c = np.clip(coords, 0, F - 1)
    i0 = np.floor(c).astype(np.int64)
    i1 = np.minimum(i0 + 1, F - 1)
    w = (c - i0).astype(np.float32)[None, :, None]
    out = fd[:, i0, :] * (1.0 - w) + fd[:, i1, :] * w
    out[:, ~valid, :] = 0.0
    return out.astype(np.float32)


def augment_stretch(fd, mo, y, s):
    F = fd.shape[1]
    fd = _interp_freq(fd, np.arange(F, dtype=np.float32) / float(s))
    T = fd.shape[0]
    coords_t = np.arange(T, dtype=np.float32) * float(s)
    fd = _interp_time(fd, coords_t)
    mo = _interp_time(mo, coords_t) * float(s)
    y = _interp_time(y, coords_t) * float(s)
    return fd.astype(np.float32), mo.astype(np.float32), y.astype(np.float32)

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--dataset',choices=['bami1','bami2','wesad','wesad4','wesad1'],required=True)
 ap.add_argument('--data-root',default='')
 ap.add_argument('--folds-json',default='')
 ap.add_argument('--folds',default='0-24')
 ap.add_argument('--out-root',required=True)
 ap.add_argument('--steps',type=int,default=1000)
 ap.add_argument('--eval-every',type=int,default=200)
 ap.add_argument('--batch-size',type=int,default=16)
 ap.add_argument('--crop',type=int,default=128)
 ap.add_argument('--lr',type=float,default=2e-4)
 ap.add_argument('--seed',type=int,default=0)
 ap.add_argument('--init-root',default='')
 ap.add_argument('--aug-stretch-prob',type=float,default=0.0)
 ap.add_argument('--aug-stretch-low',type=float,default=0.75)
 ap.add_argument('--aug-stretch-high',type=float,default=1.25)
 ap.add_argument('--aug-root',default='')
 ap.add_argument('--aug-factors',default='')
 ap.add_argument('--aug-prob',type=float,default=0.5)
 args=ap.parse_args(); dev=torch.device('cuda')
 if args.dataset in ('wesad','wesad4','wesad1'):
  out_data={'wesad4':'data/data_freq_wesad_4ch_80bin_2s','wesad1':'data/data_freq_wesad_fuseonly_80bin_2s'}.get(args.dataset,'data/data_freq_wesad_80bin_2s'); base_dir=os.path.join(out_data,'wesad')
  fold_path=args.folds_json or os.path.join(out_data,'wesad_folds.json'); res_ch={'wesad4':4,'wesad1':1}.get(args.dataset,2)
 else:
  ds=1 if args.dataset=='bami1' else 2
  base_dir=os.path.join(DATA_ROOT,f'bami{ds}')
  fold_path=args.folds_json or os.path.join(DATA_ROOT,f'bami{ds}_folds.json'); res_ch=4
 folds=json.load(open(fold_path))
 if '-' in args.folds: a,b=args.folds.split('-'); ids=set(range(int(a),int(b)+1))
 else: ids=set(int(x) for x in args.folds.split(','))
 random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
 grid=torch.arange(35.0,235.0,2.5,device=dev)
 for f in folds:
  k=f['fold']
  if k not in ids: continue
  test_sub=f['test'][0]; val_sub=f['val'][0]
  subs=f['subjects']; tr_subs=[s for s in subs if s not in (test_sub,val_sub)]
  data={}; aug_data={}
  aug_factors=[float(x) for x in args.aug_factors.split(',')] if args.aug_factors else []
  for s in subs:
   z=np.load(os.path.join(base_dir,s+'.npz'))
   data[s]=(z['fd'].astype(np.float32),z['motion'].astype(np.float32),((z['hr'][:,0]+1)*100).astype(np.float32))
   vers=[]
   if args.aug_root and aug_factors:
    for sf in aug_factors:
     ap=os.path.join(args.aug_root,f'aug_time_s{sf:.4f}','wesad',s+'.npz')
     if not os.path.exists(ap):
      ap=os.path.join(args.aug_root,f'aug_time_s{sf:.2f}','wesad',s+'.npz')
     if os.path.exists(ap):
      zz=np.load(ap)
      vers.append((zz['fd'].astype(np.float32),zz['motion'].astype(np.float32),((zz['hr'][:,0]+1)*100).astype(np.float32)))
   aug_data[s]=vers
  outd=os.path.join(args.out_root,f'fold{k}'); os.makedirs(outd,exist_ok=True)
  ckpath=os.path.join(outd,'best.pth')
  if os.path.exists(ckpath):
   ck=torch.load(ckpath,map_location=dev,weights_only=False)
   print('skip fold',k,flush=True); continue
  model=FreqUNet(in_channels=res_ch+1,base=16,max_channels=32,down_stages=4,n_bins=80,hr_min=35.0,hr_step=2.5,
                 norm_type='window_groupnorm',norm_window=40,window_mode='steps',
                 bottleneck_lstm=True,lstm_hidden=16,limited_lookahead=2).to(dev)
  if args.init_root:
   oldck=torch.load(os.path.join(args.init_root,f'fold{k}','best.pth'),map_location=dev,weights_only=False)
   model.load_state_dict(oldck['model']); print('loaded init',k,flush=True)
  opt=torch.optim.Adam(model.parameters(),lr=args.lr)
  sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(args.steps,1))
  D=2
  def eval_sub(sub):
   model.eval(); fd,mo,true=data[sub]
   with torch.no_grad():
    lg=model(torch.from_numpy(fd).unsqueeze(0).to(dev),torch.from_numpy(mo).unsqueeze(0).to(dev))[1][0]
   T=len(true); use=lg[6:T-D].cpu()
   prob=torch.softmax(use,-1).numpy(); pred=(prob*grid.cpu().numpy()).sum(-1)
   model.train(); return float(np.mean(np.abs(pred-true[6:T-D])))
  best=eval_sub(val_sub); beststep=0
  torch.save({'model':model.state_dict(),'config':{'model':'freq_tf_unet','unet_causal':False,'unet_lookahead':0,'unet_limited_lookahead':2,'unet_n_bins':80,'unet_hr_min':35.0,'unet_hr_step':2.5,'res_channels':res_ch,'unet_norm':'window_groupnorm','unet_norm_window':40,'unet_window_mode':'steps','unet_bottleneck_lstm':True,'unet_lstm_hidden':16,'unet_bottleneck_type':'lstm'},'args':vars(args),'step':0,'val_raw':best},ckpath)
  t0=time.time()
  for step in range(1,args.steps+1):
   model.train(); fds=[]; mos=[]; ys=[]
   for _ in range(args.batch_size):
    s=random.choice(tr_subs)
    if aug_data[s] and random.random()<args.aug_prob:
     fd,mo,true=random.choice(aug_data[s])
    else:
     fd,mo,true=data[s]
    T=len(true)
    st=random.randint(0,max(0,T-args.crop)); en=st+args.crop
    fdc=fd[st:en].copy(); moc=mo[st:en].copy(); yc=true[st:en].copy()
    if args.aug_stretch_prob>0 and random.random()<args.aug_stretch_prob:
     smin=max(args.aug_stretch_low,35.0/float(yc.min()))
     smax=min(args.aug_stretch_high,232.5/float(yc.max()))
     if smin<=smax:
      sc=random.uniform(smin,smax)
      fdc,moc,yc=augment_stretch(fdc,moc,yc,sc)
    fds.append(fdc); mos.append(moc); ys.append(yc)
   x=torch.from_numpy(np.stack(fds)).to(dev); m=torch.from_numpy(np.stack(mos)).to(dev); y=torch.from_numpy(np.stack(ys)).to(dev)
   logits=model(x,m)[1][:,:-D,:]; y=y[:,:-D]
   loss=soft_loss(logits,y,grid)
   opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step(); sched.step()
   if step%args.eval_every==0 or step==args.steps:
    v=eval_sub(val_sub); mark=''
    if v<best:
     best=v; beststep=step
     torch.save({'model':model.state_dict(),'config':{'model':'freq_tf_unet','unet_causal':False,'unet_lookahead':0,'unet_limited_lookahead':2,'unet_n_bins':80,'unet_hr_min':35.0,'unet_hr_step':2.5,'res_channels':res_ch,'unet_norm':'window_groupnorm','unet_norm_window':40,'unet_window_mode':'steps','unet_bottleneck_lstm':True,'unet_lstm_hidden':16,'unet_bottleneck_type':'lstm'},'args':vars(args),'step':step,'val_raw':v},ckpath); mark=' *'
    print(f'{args.dataset} fold{k} step {step} loss {loss.item():.4f} val {v:.3f} best {best:.3f} ({time.time()-t0:.1f}s){mark}',flush=True)
  print(args.dataset,'fold',k,'done beststep',beststep,flush=True)
if __name__=='__main__': main()
