"""Locked packaging case study; CPU inference, no tuning."""
import csv, json, time, sys, hashlib
from pathlib import Path
import cv2, torch, numpy as np
from PIL import Image
from ultralytics import YOLO
from sklearn.metrics import f1_score, precision_score, recall_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from train_custom_v3b import CustomCNNV3B
from src.custom_cnn import make_model
from src.bottle_dataset import transform,LABELS
WEIGHTS=ROOT/'runs/classifiers'
MODELS={'custom':('custom_cnn_v3b_seed42',[.1,.12,.14]),'mobilenet':('mobilenet_baseline_v2',[.1,.62,.25])}
DETECTOR=ROOT/'runs/detector/yolov8n_baseline_v2/weights/best.pt'
RAW=ROOT/'dataset/raw_v2_new'

def load_models():
    torch.set_num_threads(4)
    detector=YOLO(str(DETECTOR))
    models={}
    for k,(folder,t) in MODELS.items():
        model=CustomCNNV3B() if k=='custom' else make_model('mobilenet',False)
        ck=torch.load(WEIGHTS/folder/'best.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(ck['model_state'],strict=True);model.eval()
        models[k]=(model,np.array(t))
    return detector,models

def boxes(detector,im):
    r=detector.predict(im,imgsz=640,conf=.25,iou=.45,device='cpu',verbose=False)[0]
    h,w=im.shape[:2]; out=[]
    for b,c in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy()):
        x1,y1,x2,y2=b
        x1,y1=max(0,int(np.floor(x1))),max(0,int(np.floor(y1)))
        x2,y2=min(w,int(np.ceil(x2))),min(h,int(np.ceil(y2)))
        if x2>x1 and y2>y1:out.append((x1,y1,x2,y2,float(c)))
    return out

@torch.inference_mode()
def classify(model,crop):
    x=transform(False)(Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))).unsqueeze(0)
    return model(x).sigmoid().cpu().numpy()[0]

def read_image(p):
    im=cv2.imdecode(np.fromfile(p,dtype=np.uint8),cv2.IMREAD_COLOR)
    if im is None:raise ValueError(str(p))
    return im

def main():
    with (ROOT/'runs/new_capture_audit/packaging_verified_manifest.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    assert len(rows)==69 and len({r['image'] for r in rows})==69
    assert {r['physical_bottle_id'] for r in rows}=={'DASANI_02','VIVANT_01'}
    for r in rows:
        assert r['status']=='VERIFIED' and r['role']=='case_study_test' and r['exclude_development_v2_train_val'].lower()=='true'
        assert all(r[k]==r['observed_'+k] and r[k] in ('0','1') for k in LABELS)
        assert (RAW/r['image']).is_file(),r['image']
    out=ROOT/'runs/packaging_case_study_final';out.mkdir(parents=True,exist_ok=False)
    det,models=load_models(); records=[]
    for r in rows:
        im=read_image(RAW/r['image']); start=time.perf_counter(); bb=boxes(det,im)
        rec=dict(image=r['image'],bottle=r['physical_bottle_id'],state=r['state'],detections=len(bb),detector_ms=round((time.perf_counter()-start)*1000,2))
        truth=[int(r[k]) for k in LABELS];rec.update({'true_'+k:v for k,v in zip(LABELS,truth)})
        # Single expected bottle. Ambiguous multiple boxes are abstentions, not cherry-picked.
        if len(bb)==1:
            x1,y1,x2,y2,c=bb[0];crop=im[y1:y2,x1:x2];rec.update(box=str(bb[0][:4]),confidence=c)
        else:rec.update(box='',confidence='')
        for name,(model,t) in models.items():
            start=time.perf_counter();p=classify(model,crop) if len(bb)==1 else None
            pred=(p>=t).astype(int) if p is not None else None
            rec.update({name+'_prob_'+k:float(p[j]) if p is not None else '' for j,k in enumerate(LABELS)})
            rec.update({name+'_pred_'+k:int(pred[j]) if pred is not None else '' for j,k in enumerate(LABELS)})
            rec[name+'_exact']=int(pred is not None and np.array_equal(pred,truth));rec[name+'_ms']=round((time.perf_counter()-start)*1000,2) if p is not None else ''
        records.append(rec);print(len(records),'/',len(rows),r['state'],'boxes',len(bb),flush=True)
    with (out/'predictions.csv').open('w',encoding='utf-8',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    valid=[r for r in records if r['detections']==1]
    summary={'images':len(records),'physical_bottles':2,'single_detection':len(valid),'no_detection':sum(r['detections']==0 for r in records),'multiple_detection':sum(r['detections']>1 for r in records),'detector_conf':.25,'note':'No manual bounding box ground truth; single detection is coverage, not verified localization or mAP. Repeated images of two bottles, not population-level independent test. Conditional metrics exclude abstentions; end-to-end exact counts them as failures.','models':{}}
    for name,(_,t) in models.items():
        y=np.array([[r['true_'+k] for k in LABELS] for r in valid]);p=np.array([[r[name+'_pred_'+k] for k in LABELS] for r in valid]);n=sum(r[name+'_exact'] for r in records)
        m={'thresholds':t.tolist(),'end_to_end_exact_correct':n,'end_to_end_exact_match':n/len(records),'conditional_exact_match':n/len(valid) if valid else None,'conditional_macro_f1':float(f1_score(y,p,average='macro',zero_division=0)) if valid else None,'conditional_micro_f1':float(f1_score(y,p,average='micro',zero_division=0)) if valid else None,'per_label':{}}
        if valid:
            for j,k in enumerate(LABELS):m['per_label'][k]={'precision':float(precision_score(y[:,j],p[:,j],zero_division=0)),'recall':float(recall_score(y[:,j],p[:,j],zero_division=0)),'f1':float(f1_score(y[:,j],p[:,j],zero_division=0))}
        m['by_bottle']={b:{'n':sum(r['bottle']==b for r in records),'exact_correct':sum(r[name+'_exact'] for r in records if r['bottle']==b)} for b in ('DASANI_02','VIVANT_01')};summary['models'][name]=m
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
