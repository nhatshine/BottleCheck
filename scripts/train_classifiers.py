import argparse,csv,json,random,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score,precision_score,recall_score,average_precision_score,accuracy_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.bottle_dataset import BottleDataset,LABELS
from src.custom_cnn import make_model

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

def metrics(y,p):
    pred=(p>=.5).astype(int)
    per={}
    for i,k in enumerate(LABELS):
        a,b=y[:,i],pred[:,i]
        per[k]={'positive_support':int(a.sum()),'negative_support':int(len(a)-a.sum()),'precision':float(precision_score(a,b,zero_division=0)),'recall':float(recall_score(a,b,zero_division=0)),'f1':float(f1_score(a,b,zero_division=0)),'average_precision':float(average_precision_score(a,p[:,i])) if 0<a.sum()<len(a) else None}
    return {'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),'micro_f1':float(f1_score(y,pred,average='micro',zero_division=0)),'exact_match':float(accuracy_score(y,pred)),'per_label':per}

@torch.inference_mode()
def evaluate(model,loader,device):
    model.eval(); ys=[];ps=[];ids=[];loss=0.; n=0
    for x,y,ri in loader:
        x,y=x.to(device),y.to(device); z=model(x)
        loss+=nn.functional.binary_cross_entropy_with_logits(z,y,reduction='sum').item();n+=y.numel()
        ys.append(y.cpu().numpy());ps.append(z.sigmoid().cpu().numpy());ids.extend(ri)
    y,p=np.concatenate(ys),np.concatenate(ps)
    return loss/n,metrics(y,p),y,p,ids

def main(default_model=None):
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['custom','mobilenet'],default=default_model or 'custom');p.add_argument('--data',type=Path,default=ROOT/'dataset/development_v1/cnn');p.add_argument('--epochs',type=int,default=100);p.add_argument('--batch',type=int,default=32);p.add_argument('--patience',type=int,default=15);p.add_argument('--lr',type=float,default=.001);p.add_argument('--seed',type=int,default=42);p.add_argument('--device',default='cuda');p.add_argument('--name',default=None);p.add_argument('--scratch',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.smoke:
        torch.set_num_threads(2);train=BottleDataset(a.data,'train');val=BottleDataset(a.data,'val');x,y,_=next(iter(DataLoader(train,batch_size=2)));model=make_model(a.model);z=model(x);assert z.shape==y.shape==(2,3);assert torch.isfinite(nn.functional.binary_cross_entropy_with_logits(z,y));print(f'SMOKE PASS {a.model}: train={len(train)} val={len(val)} output={tuple(z.shape)}');return
    if a.device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; do not silently train on CPU.')
    if min(a.epochs,a.batch,a.patience)<1: raise ValueError('epochs, batch, patience must be positive')
    seed_all(a.seed);device=torch.device(a.device)
    train=BottleDataset(a.data,'train',True);val=BottleDataset(a.data,'val')
    if {r['image_id'] for r in train.rows}&{r['image_id'] for r in val.rows}: raise ValueError('Source image leakage')
    out=ROOT/'runs/classifiers'/(a.name or a.model);out.mkdir(parents=True,exist_ok=False)
    pretrained=a.model=='mobilenet' and not a.scratch
    config={**vars(a),'data':str(a.data),'pretrained':pretrained,'labels':LABELS,'threshold':.5,'evaluation':'source-held-out development validation; not independent test'}
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    model=make_model(a.model,pretrained).to(device);opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4);lossfn=nn.BCEWithLogitsLoss()
    tr=DataLoader(train,batch_size=a.batch,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(a.seed));va=DataLoader(val,batch_size=a.batch,num_workers=0)
    best=-1.;wait=0;history=[]
    for ep in range(1,a.epochs+1):
        start=time.perf_counter();model.train();total=0.;n=0
        for x,y,_ in tr:
            x,y=x.to(device),y.to(device);opt.zero_grad(set_to_none=True);loss=lossfn(model(x),y);loss.backward();opt.step();total+=loss.item()*len(x);n+=len(x)
        vl,m,_,_,_=evaluate(model,va,device);score=m['macro_f1'];row={'epoch':ep,'train_loss':total/n,'val_loss':vl,'val_macro_f1':score,'val_micro_f1':m['micro_f1'],'val_exact_match':m['exact_match'],'seconds':time.perf_counter()-start};history.append(row);print(json.dumps(row),flush=True)
        with (out/'history.csv').open('w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(history)
        ck={'model_name':a.model,'model_state':model.state_dict(),'epoch':ep,'config':config}
        torch.save({**ck,'optimizer_state':opt.state_dict()},out/'last.pt')
        if score>best: best=score;wait=0;torch.save(ck,out/'best.pt')
        else: wait+=1
        if wait>=a.patience: break
    ck=torch.load(out/'best.pt',map_location=device,weights_only=True);model.load_state_dict(ck['model_state']);vl,m,y,pred,ids=evaluate(model,va,device)
    result={'model':a.model,'best_epoch':ck['epoch'],'parameters':sum(p.numel() for p in model.parameters()),'val_loss':vl,'validation_samples':len(y),'threshold':.5,'independent_test':False,**m}
    (out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    with (out/'val_predictions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['roi_id',*[f'true_{k}' for k in LABELS],*[f'prob_{k}' for k in LABELS]]);w.writerows([i,*a.tolist(),*b.tolist()] for i,a,b in zip(ids,y,pred))
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
