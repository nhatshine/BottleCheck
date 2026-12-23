"""Experimental waterline V3. Uses frozen V2 manual normal references; no volume inference."""
import argparse,csv,json
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import fill_level_v2 as old
ROOT=old.ROOT
OUT=ROOT/'runs/fill_calibration_v3'

def load_config():
    return json.loads((old.OUT/'config.json').read_text(encoding='utf-8'))

def select_target(bb,shape):
    h,w=shape[:2]; candidates=[]
    for b in bb:
        x1,y1,x2,y2,c=b; bh=y2-y1; bw=x2-x1
        if bw<=0 or bh<.25*h or not 1.4<=bh/bw<=6.5 or c<.40:continue
        d=abs((x1+x2)/2/w-.5)
        if d>.25:continue
        score=c+.35*(bh/h)-.8*d
        candidates.append((score,b))
    candidates.sort(reverse=True)
    if not candidates:return None
    if len(candidates)>1 and candidates[0][0]-candidates[1][0]<.08:return None
    return candidates[0][1]

def inspect_fill(crop,brand,config):
    def result(state='UNKNOWN',y=None,score=0.,reason='no reliable horizontal line'):
        return dict(state=state,line_y=y,score=float(score),reason=reason)
    ref=config.get('brands',{}).get(brand.lower())
    if not ref:return result(reason='uncalibrated brand')
    h,w=crop.shape[:2]
    if h<100 or w<25 or not 1.4<=h/w<=6.5:return result(reason='invalid crop geometry')
    g=cv2.cvtColor(cv2.resize(crop,(120,320)),cv2.COLOR_BGR2GRAY)
    g=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(g)
    g=cv2.GaussianBlur(g,(5,5),0)
    d=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)[:,25:95]
    mag=np.abs(d); profile=np.median(mag,axis=1)
    lo=max(20,int((ref['normal_y']-.17)*320));hi=min(208,int((ref['normal_y']+.25)*320))
    if hi-lo<8:return result(reason='invalid search band')
    local=profile[lo:hi];med=float(np.median(local));mad=float(np.median(np.abs(local-med)))
    edge=cv2.Canny(g,35,100);edge[:lo]=0;edge[hi:]=0;edge[:,:25]=0;edge[:,95:]=0
    lines=cv2.HoughLinesP(edge,1,np.pi/180,threshold=18,minLineLength=24,maxLineGap=12)
    horizontal=[]
    if lines is not None:
        for x1,y1,x2,y2 in np.asarray(lines).reshape(-1,4):
            dx=abs(int(x2)-int(x1));dy=abs(int(y2)-int(y1))
            if dx>=24 and dy<=max(3,.12*dx):horizontal.append(((y1+y2)/2,dx/70))
    cand=[]
    for y in range(lo+2,hi-2):
        if profile[y]<max(profile[y-2:y+3]):continue
        z=(float(profile[y])-med)/max(mad,3.)
        support=float(np.mean(np.max(mag[y-2:y+3],axis=0)>max(15.,med+1.5*mad)))
        line=max((s for yy,s in horizontal if abs(yy-y)<=5),default=0.)
        sign=max(float(np.mean(d[y]>0)),float(np.mean(d[y]<0)))
        score=z+2*support+2*line+sign
        if z>=2.5 and support>=.40 and (line>=.35 or support>=.70):cand.append((score,y))
    if not cand:return result()
    cand.sort(reverse=True);score,y=cand[0]
    if any(s>=.90*score and abs(yy-y)>10 for s,yy in cand[1:]):return result(score=score,reason='competing horizontal lines')
    ratio=y/320.;delta=ratio-ref['normal_y'];tol=ref['tolerance']
    state='underfilled' if delta>tol else 'overfilled' if delta< -tol else 'normal_fill'
    return result(state,ratio,score,'heuristic horizontal candidate; not volume measurement')

def evaluate(split):
    from test_packaging_final import boxes,DETECTOR
    from ultralytics import YOLO
    cfg=load_config();det=YOLO(str(DETECTOR));rows=[dict(r,source='original') for r in old.load_rows()]
    with (ROOT/'runs/fill_supplement_review/review.csv').open(encoding='utf-8-sig',newline='') as f:extra=list(csv.DictReader(f))
    if len(extra)!=50 or len({r['image'] for r in extra})!=50:raise ValueError('Incomplete supplement review')
    rows.extend(dict(r,source='supplement') for r in extra if r['visual_status']=='VERIFIED')
    rows=[r for r in rows if (r['physical_bottle_id']=='DASANI_02')==(split=='heldout')]
    out=OUT/split;out.mkdir(parents=True,exist_ok=False);records=[]
    for i,r in enumerate(rows):
        im=old.read_image((old.RAW if r['source']=='original' else ROOT/'dataset/raw_fill_supplement')/r['image']);bb=boxes(det,im);b=select_target(bb,im.shape);view=im.copy()
        if b:
            x1,y1,x2,y2,c=b;pred=inspect_fill(im[y1:y2,x1:x2],r['brand'],cfg);cv2.rectangle(view,(x1,y1),(x2,y2),(0,255,255),2)
            if pred['line_y'] is not None:
                yy=y1+round(pred['line_y']*(y2-y1));cv2.line(view,(x1,yy),(x2,yy),(0,0,255),2)
        else:pred=dict(state='UNKNOWN',line_y=None,score=0.,reason='ambiguous or missing target')
        cv2.putText(view,f"{r['fill_label']} -> {pred['state']}",(10,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2)
        cv2.imwrite(str(out/f'{i+1:03d}.jpg'),view)
        records.append(dict(image=r['image'],source=r['source'],bottle=r['physical_bottle_id'],truth=r['fill_label'],box=str(b),**pred));print(i+1,'/',len(rows),pred['state'],flush=True)
    n=len(records);known=sum(r['state']!='UNKNOWN' for r in records);correct=sum(r['state']==r['truth'] for r in records)
    summary=dict(split=split,images=n,known=known,unknown=n-known,correct=correct,all_image_accuracy=correct/n,conditional_accuracy=correct/known if known else None,unknown_reasons=dict(Counter(r['reason'] for r in records if r['state']=='UNKNOWN')),by_class={k:dict(n=sum(r['truth']==k for r in records),correct=sum(r['truth']==k and r['state']==k for r in records)) for k in sorted({r['truth'] for r in records})},note='Relative fill states; repeated physical bottles; experimental heuristic; no volume inference.')
    with (out/'predictions.csv').open('w',newline='',encoding='utf-8') as f:wr=csv.DictWriter(f,fieldnames=list(records[0]));wr.writeheader();wr.writerows(records)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['development','heldout']);evaluate(p.parse_args().mode)

