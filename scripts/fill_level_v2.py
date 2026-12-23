"""Waterline prototype for upright, known-brand PET bottles. No volume inference."""
import argparse, csv, json
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/fill_calibration_v2'
RAW=ROOT/'dataset/raw_v2_new'
MANIFEST=ROOT/'runs/new_capture_audit/fill_verified_manifest.csv'


def detect_line(crop):
    """Return normalized y and evidence score, or None. Fixed heuristic, not calibrated probability."""
    h,w=crop.shape[:2]
    if h<100 or w<25 or not 1.4 <= h/w <= 6.5:
        return None,0.
    g=cv2.cvtColor(cv2.resize(crop,(120,320)),cv2.COLOR_BGR2GRAY)
    g=cv2.GaussianBlur(g,(5,5),0)
    dy=np.abs(cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3))[:,30:90]
    # Require a horizontal response across the central strip, not just one bright pixel.
    profile=np.median(dy,axis=1)
    lo,hi=32,145
    local=profile[lo:hi]
    med=float(np.median(local)); mad=float(np.median(np.abs(local-med)))
    candidates=[i for i in range(lo+2,hi-2) if profile[i]>=max(profile[i-2:i+3])]
    if not candidates:return None,0.
    y=max(candidates,key=lambda i:profile[i])
    score=(float(profile[y])-med)/max(mad,3.)
    support=float(np.mean(np.max(dy[y-2:y+3],axis=0)>max(18.,med+2*mad)))
    competing=[float(profile[i]) for i in candidates if abs(i-y)>9]
    if score<4 or support<.60 or (competing and profile[y]<1.20*max(competing)):
        return None,score
    return y/320.,score


def inspect_fill(crop,brand,config):
    ref=config.get('brands',{}).get(brand.lower())
    if not ref:return {'state':'UNKNOWN','line_y':None,'score':0.,'reason':'uncalibrated brand'}
    y,score=detect_line(crop)
    if y is None:return {'state':'UNKNOWN','line_y':None,'score':score,'reason':'no reliable horizontal line'}
    delta=y-ref['normal_y']; tol=ref['tolerance']
    state='underfilled' if delta>tol else 'overfilled' if delta < -tol else 'normal_fill'
    return {'state':state,'line_y':y,'score':score,'reason':'heuristic candidate; not volume measurement'}


def load_rows():
    with MANIFEST.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==71 and all(r['status']=='VERIFIED' for r in rows)
    return rows


def read_image(p):
    im=cv2.imdecode(np.fromfile(p,dtype=np.uint8),cv2.IMREAD_COLOR)
    if im is None:raise ValueError(str(p))
    return im


def calibrate():
    if (OUT/'config.json').exists():raise FileExistsError('Calibration exists; preserve config.json')
    OUT.mkdir(parents=True,exist_ok=True)
    refs={}; records=[]
    for brand,bottle in [('dasani','DASANI_01'),('vivant','VIVANT_01')]:
        rows=sorted([r for r in load_rows() if r['physical_bottle_id']==bottle and r['fill_label']=='normal_fill' and r['role']=='fill_development'],key=lambda r:r['image'])
        if len(rows)<3:raise ValueError('Missing development references: '+bottle)
        ys=[]
        for i in [0,len(rows)//2,len(rows)-1]:
            r=rows[i]; im=read_image(RAW/r['image']);h,w=im.shape[:2];scale=min(1.,1000/w,650/h)
            disp=cv2.resize(im,(round(w*scale),round(h*scale)))
            title=f'{brand} {len(ys)+1}/3: drag FULL bottle, ENTER'
            x,y,bw,bh=map(int,cv2.selectROI(title,disp,showCrosshair=True,fromCenter=False));cv2.destroyWindow(title)
            if not bw or not bh:raise RuntimeError('Calibration cancelled; rerun')
            crop=disp[y:y+bh,x:x+bw].copy(); ch,cw=crop.shape[:2]; s=min(3.,600/ch,600/cw); view=cv2.resize(crop,(max(1,round(cw*s)),max(1,round(ch*s))))
            win='Click actual WATERLINE then ENTER (ESC cancel)'; clicked=[]
            def mouse(event,xx,yy,flags,param):
                if event==cv2.EVENT_LBUTTONDOWN:clicked[:]=[yy]
            cv2.namedWindow(win);cv2.setMouseCallback(win,mouse)
            while True:
                canvas=view.copy()
                if clicked:cv2.line(canvas,(0,clicked[0]),(canvas.shape[1]-1,clicked[0]),(0,255,255),2)
                cv2.imshow(win,canvas);k=cv2.waitKey(30)&255
                if k==27:cv2.destroyAllWindows();raise RuntimeError('Calibration cancelled; rerun')
                if k in (10,13,32) and clicked:break
            cv2.destroyWindow(win)
            ratio=clicked[0]/view.shape[0]
            if not .05<ratio<.65:raise ValueError('Waterline outside expected upright bottle region; rerun')
            ys.append(ratio);records.append({'image':r['image'],'brand':brand,'manual_y':ratio,'display_box':[x,y,bw,bh],'display_scale':scale})
        ref=float(np.median(ys));tol=max(.025,max(abs(v-ref) for v in ys)+.01)
        refs[brand]={'normal_y':ref,'tolerance':tol,'reference_count':3}
    config={'brands':refs,'method':'manual normal reference; fixed Sobel heuristic; no heldout used; thresholds are relative heights, not volume','records':records}
    (OUT/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(json.dumps(config,indent=2));print('FILL CALIBRATION SAVED')


def evaluate(split):
    from test_packaging_final import boxes, DETECTOR
    from ultralytics import YOLO
    cfg=json.loads((OUT/'config.json').read_text());det=YOLO(str(DETECTOR))
    rows=[dict(r,source='original') for r in load_rows()]
    supplement=ROOT/'runs/fill_supplement_review/review.csv'
    with supplement.open(encoding='utf-8-sig',newline='') as f: extra=list(csv.DictReader(f))
    if len(extra)!=50 or len({r['image'] for r in extra})!=50:raise ValueError('Complete supplement review first')
    rows.extend(dict(r,source='supplement') for r in extra if r['visual_status']=='VERIFIED')
    rows=[r for r in rows if (r['physical_bottle_id']=='DASANI_02')==(split=='heldout')]
    results=[]
    for r in rows:
        im=read_image((RAW if r['source']=='original' else ROOT/'dataset/raw_fill_supplement')/r['image']);h,w=im.shape[:2]
        # Fixed central inspection zone for these single-target images. Never use labels to select a box.
        candidates=[b for b in boxes(det,im) if .25*w <= (b[0]+b[2])/2 <= .75*w and b[3]-b[1]>=.35*h and 1.4<=(b[3]-b[1])/(b[2]-b[0])<=6.5 and b[4]>=.5]
        if len(candidates)==1:
            x1,y1,x2,y2,_=candidates[0];pred=inspect_fill(im[y1:y2,x1:x2],r['brand'],cfg)
        else:pred={'state':'UNKNOWN','line_y':None,'score':0.,'reason':'ambiguous or missing target'}
        results.append(dict(image=r['image'],source=r['source'],bottle=r['physical_bottle_id'],truth=r['fill_label'],**pred));print(len(results),'/',len(rows),pred['state'],flush=True)
    known=[r for r in results if r['state']!='UNKNOWN'];correct=sum(r['state']==r['truth'] for r in results)
    summary={'split':split,'images':len(rows),'known':len(known),'unknown':len(rows)-len(known),'correct':correct,'all_image_accuracy':correct/len(rows),'conditional_accuracy':correct/len(known) if known else None,'by_class':{k:{'n':sum(r['truth']==k for r in results),'correct':sum(r['truth']==k and r['state']==k for r in results)} for k in sorted({r['truth'] for r in results})},'note':'Repeated images of three physical bottles; development includes calibration references; supplemental eligibility manually reviewed; labels are relative fill states, not measured volume.'}
    p=OUT/f'{split}_predictions.csv'
    if p.exists():raise FileExistsError(p)
    with p.open('w',newline='',encoding='utf-8') as f:wr=csv.DictWriter(f,fieldnames=list(results[0]));wr.writeheader();wr.writerows(results)
    (OUT/f'{split}_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['calibrate','development','heldout']);a=p.parse_args()
    if a.mode=='calibrate':calibrate()
    else:evaluate(a.mode)
