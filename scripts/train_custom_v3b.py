"""V3-B: residual CNN with spatial pooling, same V3-A training recipe; no case-study access."""
import argparse,csv,json,sys,time,hashlib
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms as T
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.bottle_dataset import BottleDataset,LABELS,Letterbox,MEAN,STD
from train_classifiers import seed_all,evaluate

class ResidualBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout))
        self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=2, bias=False), nn.BatchNorm2d(cout))
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.act(self.main(x) + self.skip(x))

class CustomCNNV3B(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            ResidualBlock(32, 64), ResidualBlock(64, 128), ResidualBlock(128, 160))
        self.spatial = nn.AdaptiveAvgPool2d((3, 1))
        self.maximum = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(nn.Linear(640, 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, 3))
    def forward(self, x):
        x = self.features(x)
        return self.head(torch.cat((self.spatial(x).flatten(1), self.maximum(x).flatten(1)), dim=1))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cuda')
    p.add_argument('--name',default='custom_cnn_v3b_seed42')
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if min(a.epochs,a.batch)<1 or a.batch<2: p.error('Invalid epochs/batch')
    if Path(a.name).name!=a.name or a.name in ('','.','..'): p.error('Invalid run name')
    if a.device.startswith('cuda') and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    seed_all(a.seed);device=torch.device(a.device)
    data=ROOT/'dataset/development_v2/cnn'
    train=BottleDataset(data,'train',True);val=BottleDataset(data,'val')
    if (len(train),len(val))!=(532,133): raise ValueError('Unexpected V2 counts')
    for key in ('roi_id','image_id','group_id'):
        if any(not r.get(key) for r in train.rows+val.rows): raise ValueError('Missing '+key)
        if {r[key] for r in train.rows}&{r[key] for r in val.rows}: raise ValueError('Leakage: '+key)
    train.tf=T.Compose([Letterbox(),T.RandomHorizontalFlip(.5),T.RandomAffine(degrees=5,translate=(.015,.015),scale=(.92,1.0),interpolation=T.InterpolationMode.BILINEAR,fill=114),T.ColorJitter(brightness=.20,contrast=.20,saturation=.08),T.ToTensor(),T.Normalize(MEAN,STD)])
    model=CustomCNNV3B().to(device)
    params=sum(p.numel() for p in model.parameters())
    if not 0 < params < 1000000: raise ValueError('Parameter budget exceeded')
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0005)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=5,min_lr=1e-5)
    lossfn=nn.BCEWithLogitsLoss()
    tr=DataLoader(train,batch_size=a.batch,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(a.seed));va=DataLoader(val,batch_size=a.batch,num_workers=0)
    if a.smoke:
        x,y,_=next(iter(tr));x,y=x.to(device),y.to(device);z=model(x);loss=lossfn(z,y)
        assert z.shape==y.shape and z.shape[1]==3 and torch.isfinite(loss)
        loss.backward();opt.step();vl,m,_,_,_=evaluate(model,va,device)
        assert torch.isfinite(torch.tensor(vl));print('V3-B SMOKE PASS',len(train),len(val),params,device);return
    out=ROOT/'runs/classifiers'/a.name;out.mkdir(parents=True,exist_ok=False)
    protected=[data/'train.csv',data/'val.csv',ROOT/'src/custom_cnn.py',ROOT/'src/bottle_dataset.py',ROOT/'scripts/train_classifiers.py']
    for name in ('custom_cnn_baseline_v2','mobilenet_baseline_v2','custom_cnn_v3a_seed42'):
        protected.extend(p for p in (ROOT/'runs/classifiers'/name).glob('*') if p.is_file())
    def hashes():return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    before=hashes()
    config={**vars(a),'model':'custom_v3b','variant':'v3b','data':str(data),'pretrained':False,'labels':LABELS,'threshold':.5,'lr':.001,'weight_decay':.0005,'patience':15,'scheduler':'ReduceLROnPlateau max Macro F1 factor=.5 patience=5 min_lr=1e-5','augmentation':'flip .5, affine 5deg translate .015 scale .92-1, brightness/contrast .20 saturation .08','evaluation':'group-aware development validation; physical independence unverified'}
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    best=-1.;wait=0;history=[]
    for ep in range(1,a.epochs+1):
        start=time.perf_counter();model.train();total=0.;n=0;lr=opt.param_groups[0]['lr']
        for x,y,_ in tr:
            x,y=x.to(device),y.to(device);opt.zero_grad(set_to_none=True);loss=lossfn(model(x),y)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            loss.backward();opt.step();total+=loss.item()*len(x);n+=len(x)
        vl,m,_,_,_=evaluate(model,va,device);score=m['macro_f1'];scheduler.step(score)
        row={'epoch':ep,'train_loss':total/n,'val_loss':vl,'val_macro_f1':score,'val_micro_f1':m['micro_f1'],'val_exact_match':m['exact_match'],'lr':lr,'next_lr':opt.param_groups[0]['lr'],'seconds':time.perf_counter()-start};history.append(row);print(json.dumps(row),flush=True)
        with (out/'history.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(history)
        ck={'model_name':'custom_v3b','model_state':model.state_dict(),'epoch':ep,'config':config}
        torch.save({**ck,'optimizer_state':opt.state_dict(),'scheduler_state':scheduler.state_dict()},out/'last.pt')
        if score>best: best=score;wait=0;torch.save(ck,out/'best.pt')
        else: wait+=1
        if wait>=15:break
    ck=torch.load(out/'best.pt',map_location=device,weights_only=True);model.load_state_dict(ck['model_state']);vl,m,y,pred,ids=evaluate(model,va,device)
    if before!=hashes():raise RuntimeError('Protected files changed')
    result={'model':'custom_v3b','variant':'v3b','best_epoch':ck['epoch'],'parameters':params,'val_loss':vl,'validation_samples':len(y),'threshold':.5,'independent_test':False,'protected_files_unchanged':True,**m}
    (out/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    with (out/'val_predictions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['roi_id',*[f'true_{k}' for k in LABELS],*[f'prob_{k}' for k in LABELS]]);w.writerows([i,*u.tolist(),*v.tolist()] for i,u,v in zip(ids,y,pred))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
