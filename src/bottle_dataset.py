import csv
from pathlib import Path
from PIL import Image, ImageOps
import torch
from torchvision import transforms as T
LABELS=('no_cap','no_label','damaged_bottle')
MEAN=(.485,.456,.406)
STD=(.229,.224,.225)

class Letterbox:
    def __init__(self,size=224): self.size=size
    def __call__(self,im):
        im=ImageOps.contain(im,(self.size,self.size),Image.Resampling.BILINEAR)
        canvas=Image.new('RGB',(self.size,self.size),(114,114,114))
        canvas.paste(im,((self.size-im.width)//2,(self.size-im.height)//2))
        return canvas

def transform(training=False):
    ops=[Letterbox()]
    if training: ops += [T.RandomHorizontalFlip(.5),T.ColorJitter(brightness=.12,contrast=.12)]
    return T.Compose(ops+[T.ToTensor(),T.Normalize(MEAN,STD)])

class BottleDataset(torch.utils.data.Dataset):
    def __init__(self,root,split,training=False):
        self.root=Path(root); self.split=split
        with (self.root/f'{split}.csv').open(encoding='utf-8-sig',newline='') as f: self.rows=list(csv.DictReader(f))
        if not self.rows: raise ValueError(f'Empty split: {split}')
        ids=set()
        for r in self.rows:
            if r['roi_id'] in ids or r['split']!=split or any(r[k] not in ('0','1') for k in LABELS): raise ValueError(f'Invalid row: {r}')
            ids.add(r['roi_id'])
            if not (self.root/r['image']).is_file(): raise FileNotFoundError(r['image'])
        self.tf=transform(training)
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(self.root/r['image']) as im: x=self.tf(im.convert('RGB'))
        return x,torch.tensor([int(r[k]) for k in LABELS],dtype=torch.float32),r['roi_id']
