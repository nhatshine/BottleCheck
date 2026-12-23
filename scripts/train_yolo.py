import argparse,json
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=100);p.add_argument('--batch',type=int,default=8);p.add_argument('--name',default='yolov8n_v1');p.add_argument('--smoke',action='store_true');p.add_argument('--data',default='dataset/development_v1/yolo');a=p.parse_args()
    from ultralytics import YOLO
    import yaml
    data=(ROOT/Path(a.data)).resolve();weights=ROOT/'yolov8n.pt'
    if not weights.is_file(): raise FileNotFoundError(weights)
    for split in ('train','val'):
        images={p.stem for p in (data/'images'/split).iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png')};labels={p.stem for p in (data/'labels'/split).glob('*.txt')}
        if not images or images!=labels: raise ValueError(f'Missing image/label: {split}')
        print(split,len(images))
    model=YOLO(str(weights));assert model.names[39]=='bottle'
    if a.smoke: print('YOLO SMOKE PASS: weights and file pairs; no training');return
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    project=ROOT/'runs/detector';out=project/a.name
    if out.exists(): raise FileExistsError(out)
    # Explicit absolute root avoids Ultralytics resolving data relative to global datasets_dir.
    cfg={'path':str(data.resolve()),'train':'images/train','val':'images/val','names':{0:'bottle'}}
    project.mkdir(parents=True,exist_ok=True);config=project/f'{a.name}_data.yaml';config.write_text(yaml.safe_dump(cfg),encoding='utf-8')
    model.train(data=str(config),epochs=a.epochs,batch=a.batch,imgsz=640,device=0,workers=0,optimizer='AdamW',lr0=.001,patience=20,seed=42,deterministic=True,project=str(project),name=a.name,exist_ok=False,amp=False,plots=True)
if __name__=='__main__': main()
