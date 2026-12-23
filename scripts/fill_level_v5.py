"""Supervised classical waterline ranker (OpenCV features + logistic regression).
Development fit only; heldout is reused, not a fresh independent test.
"""
import argparse, json, csv
from collections import Counter
import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import fill_level_v4 as v4
import fill_level_v3 as v3
import fill_level_v2 as old
ROOT=old.ROOT
OUT=ROOT/'runs/fill_calibration_v5'
H,W=400,160

def features(crop):
    g=cv2.cvtColor(cv2.resize(crop,(W,H)),cv2.COLOR_BGR2GRAY)
    a=cv2.GaussianBlur(g,(5,5),0).astype(np.float32)/255
    b=cv2.GaussianBlur(cv2.createCLAHE(2.,(8,8)).apply(g),(5,5),0).astype(np.float32)/255
    cols=slice(40,120); fs=[]
    for im in (a,b):
        d=cv2.Sobel(im,cv2.CV_32F,0,1,ksize=3)[:,cols]; m=np.abs(d)
        gx=np.abs(cv2.Sobel(im,cv2.CV_32F,1,0,ksize=3)[:,cols])
        # Row-local texture and signed transition at several vertical scales.
        z=[]
        for y in range(H):
            band=m[max(0,y-2):min(H,y+3)]; p=band.max(axis=0)
            row=d[y]; vals=[np.mean(p),np.median(p),np.quantile(p,.8),np.mean(p>.07),np.mean(p>.15),np.mean(row),abs(np.mean(np.sign(row))),np.mean(gx[y]),np.std(row)]
            for k in (3,7,14):
                up=im[max(0,y-k):max(1,y),cols].mean(axis=0); dn=im[min(H-1,y+1):min(H,y+k+1) or H,cols]
                if not len(dn):dn=im[-1:,cols]
                diff=dn.mean(axis=0)-up
                vals.extend([np.mean(diff),np.mean(np.abs(diff)),np.std(diff),abs(np.mean(np.sign(diff)))])
            z.append(vals)
        fs.append(np.asarray(z))
    return np.concatenate(fs,axis=1)

def fit(rr):
    cfg=v4.fit(rr); models={}
    for brand,ref in cfg['brands'].items():
        X=[];Y=[];weights=[]
        for r in rr:
            if r['brand']!=brand:continue
            im=v4.image(r); x1,y1,x2,y2=v4.manual_box(r); f=features(im[y1:y2,x1:x2]); gt=float(r['normalized_y'])*H
            lo,hi=[int(x*H) for x in ref['search']]; yy=np.arange(max(15,lo),min(H-15,hi)); pos=yy[np.abs(yy-gt)<=4]; neg=yy[np.abs(yy-gt)>=12][::2]
            if not len(pos) or not len(neg):continue
            X.extend(f[pos]);Y.extend([1]*len(pos));weights.extend([.5/len(pos)]*len(pos));X.extend(f[neg]);Y.extend([0]*len(neg));weights.extend([.5/len(neg)]*len(neg))
        X=np.asarray(X); scaler=StandardScaler().fit(X); model=LogisticRegression(C=10,max_iter=1000,random_state=42).fit(scaler.transform(X),Y,sample_weight=weights)
        models[brand]=dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=model.coef_[0].tolist(),intercept=float(model.intercept_[0]))
    cfg['rankers']=models;cfg['method']='OpenCV row features + per-brand logistic ranking; development only';return cfg

def load_config():return json.loads((OUT/'config.json').read_text(encoding='utf-8'))

def inspect_fill(crop,brand,config):
    def result(state='UNKNOWN',y=None,score=0.,reason='weak waterline evidence'):return dict(state=state,line_y=y,score=float(score),reason=reason)
    brand=brand.lower();ref=config['brands'].get(brand); m=config['rankers'].get(brand);h,w=crop.shape[:2]
    if not ref or not m or not ref['ordered']:return result(reason='uncalibrated brand')
    if h<100 or w<25 or not 1.4<=h/w<=6.5:return result(reason='invalid crop geometry')
    f=features(crop); logits=((f-np.array(m['mean']))/np.array(m['scale']))@np.array(m['coef'])+m['intercept']; prob=1/(1+np.exp(-np.clip(logits,-40,40)))
    # Smooth only within a few rows; use annotated position ranges as weak priors.
    p=np.convolve(prob,np.array([1,2,3,2,1])/9,mode='same');lo,hi=[int(x*H) for x in ref['search']]
    yy=np.arange(max(15,lo),min(H-15,hi)); dist=np.array([min(abs(y/H-v['median'])/max(.025,(v['maximum']-v['minimum'])/2+.015) for v in ref['states'].values()) for y in yy]); scores=p[yy]-.045*np.minimum(dist,5)
    ix=int(np.argmax(scores)); y=int(yy[ix]); score=float(scores[ix]); others=np.abs(yy-y)>12
    if p[y]<.40:return result(score=score)
    if others.any() and np.max(scores[others])>score-.035:return result(score=score,reason='competing lines')
    ratio=y/H; a,b=ref['boundaries']; state='overfilled' if ratio<a else 'underfilled' if ratio>b else 'normal_fill'
    return result(state,ratio,score,'supervised classical row ranker; not volume measurement')

def evaluate(mode):
    from test_packaging_final import boxes,DETECTOR
    from ultralytics import YOLO
    OUT.mkdir(parents=True,exist_ok=True);out=OUT/mode
    if out.exists():raise FileExistsError(out)
    if mode=='development':
        rr=v4.annotations();cfg=fit(rr);v4.dump(OUT/'config.json',cfg)
    else:
        cfg=load_config();rr=[dict(r,source='original',truth=r['fill_label']) for r in old.load_rows() if r['physical_bottle_id']=='DASANI_02'];rr += [dict(r,source='supplement',truth=r['fill_label']) for r in v4.rows(ROOT/'runs/fill_supplement_review/review.csv') if r['physical_bottle_id']=='DASANI_02' and r['visual_status']=='VERIFIED'];assert len(rr)==40
    out.mkdir();det=YOLO(str(DETECTOR));auto=[];manual=[]
    for i,r in enumerate(rr):
        im=v4.image(r);view=im.copy();mb=v4.manual_box(r) if mode=='development' else None; base=dict(source=r['source'],image=r['image'],truth=r['truth']);gt=None
        if mb:
            x1,y1,x2,y2=mb;gt=y1+float(r['normalized_y'])*(y2-y1);p=inspect_fill(im[y1:y2,x1:x2],r['brand'],cfg);manual.append(dict(**base,**p,error_ratio=abs(p['line_y']-float(r['normalized_y'])) if p['line_y'] is not None else None));cv2.line(view,(int(r['left_x']),int(r['left_y'])),(int(r['right_x']),int(r['right_y'])),(0,255,0),2)
        b=v3.select_target(boxes(det,im),im.shape);p=dict(state='UNKNOWN',line_y=None,score=0.,reason='ambiguous or missing target');err=None
        if b:
            x1,y1,x2,y2,_=b;p=inspect_fill(im[y1:y2,x1:x2],r['brand'],cfg);cv2.rectangle(view,(x1,y1),(x2,y2),(0,255,255),2)
            if p['line_y'] is not None:
                yy=y1+p['line_y']*(y2-y1);cv2.line(view,(x1,round(yy)),(x2,round(yy)),(0,0,255),2)
                if mb:err=abs(yy-gt)/(mb[3]-mb[1])
        auto.append(dict(**base,**p,error_ratio=err));cv2.putText(view,f"{r['truth']} -> {p['state']}",(10,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2);cv2.imwrite(str(out/f'{i+1:03d}.jpg'),view);print(i+1,'/',len(rr),p['state'],flush=True)
    result=dict(automatic=v4.summary(auto),note='Fitted development scores are in-sample; repeated physical bottles; heldout reused; no volume measurement.');v4.write(out/'predictions.csv',auto)
    if manual:result['manual_roi']=v4.summary(manual);v4.write(out/'manual_roi.csv',manual)
    v4.dump(out/'summary.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['development','heldout']);evaluate(p.parse_args().mode)
