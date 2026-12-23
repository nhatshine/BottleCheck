"""Annotation-calibrated OpenCV heuristic. Development-only fit; no volume inference."""
import argparse, csv, json, ast
from collections import Counter
import numpy as np
import cv2
import fill_level_v2 as old
import fill_level_v3 as v3
ROOT=old.ROOT
OUT=ROOT/'runs/fill_calibration_v4'
STATES=['overfilled','normal_fill','underfilled']

def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(p,x):
    p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def write(p,rr):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def image(r):
    return old.read_image((old.RAW if r['source']=='original' else ROOT/'dataset/raw_fill_supplement')/r['image'])
def manual_box(r):return tuple(int(r[k]) for k in ('x1','y1','x2','y2'))
def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]));y=max(0,min(a[3],b[3])-max(a[1],b[1]));inter=x*y
    return inter/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
def annotations():
    rr=rows(ROOT/'runs/waterline_annotations/annotations.csv')
    assert len(rr)==81 and len({(r['source'],r['image']) for r in rr})==81
    assert all(r['physical_bottle_id'] in ('DASANI_01','VIVANT_01') and r['status']=='ANNOTATED' for r in rr)
    for r in rr:
        a=manual_box(r); x1,y1,x2,y2=a
        lx,ly,rx,ry=[int(r[k]) for k in ('left_x','left_y','right_x','right_y')]
        assert x1<=lx<rx<=x2 and y1<=ly<=y2 and y1<=ry<=y2 and x2>x1 and y2>y1,r['image']
        assert abs(float(r['normalized_y'])-((ly+ry)/2-y1)/(y2-y1))<.005,r['image']
    return rr

def fit(rr):
    brands={}
    for brand in ('dasani','vivant'):
        stats={}
        for s in STATES:
            a=np.array([float(r['normalized_y']) for r in rr if r['brand']==brand and r['truth']==s]);assert len(a)>0
            stats[s]=dict(n=len(a),minimum=float(a.min()),maximum=float(a.max()),median=float(np.median(a)),q10=float(np.quantile(a,.1)),q90=float(np.quantile(a,.9)),std=float(a.std()))
        m=[stats[s]['median'] for s in STATES]
        valid=m[0]<m[1]<m[2]
        brands[brand]=dict(states=stats,ordered=valid,boundaries=[(m[0]+m[1])/2,(m[1]+m[2])/2] if valid else [],search=[max(.03,min(v['minimum'] for v in stats.values())-.045),min(.90,max(v['maximum'] for v in stats.values())+.045)])
    return dict(brands=brands,method='Development manual annotations; median midpoint thresholds; fixed edge evidence; no heldout fit')

def load_config():return json.loads((OUT/'config.json').read_text(encoding='utf-8'))
def inspect_fill(crop,brand,config):
    def result(state='UNKNOWN',y=None,score=0.,reason='insufficient edge evidence'):return dict(state=state,line_y=y,score=float(score),reason=reason)
    ref=config['brands'].get(brand.lower());h,w=crop.shape[:2]
    if not ref or not ref['ordered']:return result(reason='unordered or absent calibration')
    if h<100 or w<25 or not 1.4<=h/w<=6.5:return result(reason='invalid crop geometry')
    g=cv2.cvtColor(cv2.resize(crop,(160,400)),cv2.COLOR_BGR2GRAY)
    g=cv2.GaussianBlur(cv2.createCLAHE(2.,(8,8)).apply(g),(5,5),0)
    d=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)[:,40:120];mag=np.abs(d)
    profile=np.median(mag,axis=1);lo,hi=[int(v*400) for v in ref['search']]
    local=profile[lo:hi];med=float(np.median(local));mad=float(np.median(np.abs(local-med)))
    candidates=[]
    for y in range(max(3,lo),min(397,hi)):
        if profile[y]<max(profile[y-2:y+3]):continue
        z=(float(profile[y])-med)/max(mad,3.)
        band=mag[y-2:y+3];support=float(np.mean(band.max(axis=0)>max(14.,med+mad)))
        coherence=abs(float(np.mean(np.sign(d[y]))))
        ratio=y/400
        distance=min(abs(ratio-v['median'])/max(.02,(v['q90']-v['q10'])/2+.012) for v in ref['states'].values())
        if z>=1.5 and support>=.40:
            score=min(z,12)+3*support+coherence-1.8*min(distance,5)
            candidates.append((score,ratio))
    if not candidates:return result()
    candidates.sort(reverse=True);score,y=candidates[0]
    if score<2:return result(score=score)
    if any(s>score-.7 and abs(yy-y)>.025 for s,yy in candidates[1:]):return result(score=score,reason='competing lines')
    a,b=ref['boundaries'];state=STATES[0] if y<a else STATES[2] if y>b else STATES[1]
    return result(state,y,score,'annotation-calibrated edge candidate')

def summary(rr):
    n=len(rr);k=sum(r['state']!='UNKNOWN' for r in rr);c=sum(r['state']==r['truth'] for r in rr)
    errors=[r['error_ratio'] for r in rr if r.get('error_ratio') is not None]
    return dict(images=n,known=k,unknown=n-k,correct=c,all_image_accuracy=c/n,conditional_accuracy=c/k if k else None,waterline_mae_ratio=float(np.mean(errors)) if errors else None,waterline_error_count=len(errors),by_class={s:dict(n=sum(r['truth']==s for r in rr),correct=sum(r['truth']==s and r['state']==s for r in rr)) for s in STATES},unknown_reasons=dict(Counter(r['reason'] for r in rr if r['state']=='UNKNOWN')))

def evaluate(mode):
    from test_packaging_final import boxes,DETECTOR
    from ultralytics import YOLO
    OUT.mkdir(parents=True,exist_ok=True)
    if mode=='development':
        rr=annotations();cfg=fit(rr);dump(OUT/'config.json',cfg)
        print(json.dumps(cfg,indent=2))
    else:
        cfg=load_config();rr=[dict(r,source='original',truth=r['fill_label']) for r in old.load_rows() if r['physical_bottle_id']=='DASANI_02']
        rr += [dict(r,source='supplement',truth=r['fill_label']) for r in rows(ROOT/'runs/fill_supplement_review/review.csv') if r['physical_bottle_id']=='DASANI_02' and r['visual_status']=='VERIFIED']
        assert len(rr)==40
    out=OUT/mode;out.mkdir(exist_ok=False);det=YOLO(str(DETECTOR));auto=[];manual=[];diag=[]
    prior={(r['source'],r['image']):r for r in rows(ROOT/'runs/fill_calibration_v3'/mode/'predictions.csv')}
    for i,r in enumerate(rr):
        im=image(r);h,w=im.shape[:2];mb=manual_box(r) if mode=='development' else None
        b=v3.select_target(boxes(det,im),im.shape);view=im.copy();base=dict(source=r['source'],image=r['image'],truth=r['truth'])
        if mb:
            x1,y1,x2,y2=mb;assert 0<=x1<x2<=w and 0<=y1<y2<=h,r['image']
            p=inspect_fill(im[y1:y2,x1:x2],r['brand'],cfg);manual.append(dict(**base,**p,error_ratio=abs(p['line_y']-float(r['normalized_y'])) if p['line_y'] is not None else None));cv2.rectangle(view,(x1,y1),(x2,y2),(255,255,0),2);cv2.line(view,(int(r['left_x']),int(r['left_y'])),(int(r['right_x']),int(r['right_y'])),(0,255,0),2)
            q=prior.get((r['source'],r['image']),{});oldbox=ast.literal_eval(q.get('box') or 'None');oldy=q.get('line_y','');old_err=None
            if oldbox and oldy not in ('',None):old_err=abs(oldbox[1]+float(oldy)*(oldbox[3]-oldbox[1])-(y1+float(r['normalized_y'])*(y2-y1)))/(y2-y1)
            diag.append(dict(**base,v3_state=q.get('state'),v3_reason=q.get('reason'),v3_iou=iou(mb,oldbox) if oldbox else None,v3_error_ratio=old_err))
        p=dict(state='UNKNOWN',line_y=None,score=0.,reason='ambiguous or missing target');err=None
        if b:
            x1,y1,x2,y2,_=b;p=inspect_fill(im[y1:y2,x1:x2],r['brand'],cfg);cv2.rectangle(view,(x1,y1),(x2,y2),(0,255,255),2)
            if p['line_y'] is not None:
                yy=y1+round(p['line_y']*(y2-y1));cv2.line(view,(x1,yy),(x2,yy),(0,0,255),2)
                if mb:err=abs(yy-(mb[1]+float(r['normalized_y'])*(mb[3]-mb[1])))/(mb[3]-mb[1])
        auto.append(dict(**base,**p,error_ratio=err,box_iou=iou(mb,b) if mb and b else None))
        cv2.putText(view,f"{r['truth']} -> {p['state']}",(10,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2);cv2.imwrite(str(out/f'{i+1:03d}.jpg'),view);print(i+1,'/',len(rr),p['state'],flush=True)
    result=dict(automatic=summary(auto),note='Development is fitted; heldout was previously examined for V3, not a fresh independent test. Manual ROI is diagnostic only.')
    write(out/'predictions.csv',auto)
    if manual:
        result['manual_roi']=summary(manual);write(out/'manual_roi.csv',manual);write(out/'v3_diagnostics.csv',diag)
        es=[r['v3_error_ratio'] for r in diag if r['v3_error_ratio'] is not None];result['v3_line_mae_ratio']=float(np.mean(es)) if es else None
        result['v3_missing_roi']=sum(r['v3_iou'] is None for r in diag);result['v3_roi_iou_below_05']=sum(r['v3_iou'] is not None and r['v3_iou']<.5 for r in diag)
    dump(out/'summary.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['development','heldout']);evaluate(p.parse_args().mode)
