"""Desktop prototype. Frame counts, not unique tracked bottles."""
import argparse, time, tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import cv2
from PIL import Image, ImageTk
import test_packaging_final as pkg
import fill_level_v5 as fill

NAMES={'no_cap':'NO CAP','no_label':'NO LABEL','damaged_bottle':'DAMAGED'}

MODES={'1. Kiểm tra lỗi bao bì':'packaging','2. Kiểm tra mực nước':'fill','3. Kiểm tra tổng hợp':'combined'}

def inspect(det, models, cfg, frame, model_name='custom', brand='dasani', mode='combined', conf=.55):
    h,w=frame.shape[:2]; view=frame.copy(); results=[]
    if mode not in MODES.values(): raise ValueError('Invalid inspection mode')
    packaging=mode!='fill'; water=mode!='packaging'
    if packaging: model, thresholds=models[model_name]
    for x1,y1,x2,y2,c in pkg.boxes(det,frame):
        bw,bh=x2-x1,y2-y1
        # Runtime geometry filter, not the single-target heldout selector.
        if c<conf or bh<max(80,.18*h) or not 1.4<=bh/bw<=6.5: continue
        crop=frame[y1:y2,x1:x2]
        clipped=x1<=1 or y1<=1 or x2>=w-1 or y2>=h-1
        flags=[]; pstate='DISABLED'
        if packaging:
            if clipped: pstate='UNKNOWN'
            else:
                probs=pkg.classify(model,crop)
                flags=[NAMES.get(k,k) for k,p,t in zip(pkg.LABELS,probs,thresholds) if p>=t]
                pstate='FAIL' if flags else 'PASS'
        if water and brand not in cfg.get('rankers', {}):
            fp={'state':'UNKNOWN','line_y':None,'reason':'uncalibrated brand'}
        elif water and not clipped and 'DAMAGED' not in flags:
            fp=fill.inspect_fill(crop,brand,cfg)
        else: fp={'state':'UNKNOWN' if water else 'DISABLED','line_y':None,'reason':'clipped/damaged ROI or module disabled' if water else 'module disabled'}
        fs=fp['state']; status='FAIL' if pstate=='FAIL' or fs in ('underfilled','overfilled') else ('UNKNOWN' if pstate=='UNKNOWN' or (water and fs!='normal_fill') else 'PASS')
        color={'PASS':(40,180,40),'FAIL':(0,0,235),'UNKNOWN':(0,180,255)}[status]
        cv2.rectangle(view,(x1,y1),(x2,y2),color,2)
        if fp['line_y'] is not None:
            yy=y1+round(fp['line_y']*bh);cv2.line(view,(x1,yy),(x2,yy),(255,180,0),2)
        i=len(results)+1
        label=f'#{i} {status} {c:.2f}'
        cv2.putText(view,label,(x1,max(18,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)
        results.append((i,status,', '.join(flags) or ('DISABLED' if not packaging else 'UNKNOWN' if clipped else 'NORMAL'),fs,c,fp.get('reason','')))
    return view,results

class App:
    BG='#edf2f7'; WHITE='#ffffff'; INK='#172b43'; MUTED='#52677e'; NAVY='#142b45'; BLUE='#1769cf'
    def __init__(self,root,det,models,cfg):
        self.root=root;self.det=det;self.models=models;self.cfg=cfg
        self.cap=None;self.job=None;self.frame=None;self.view=None;self.photo=None;self.resize_job=None
        root.title('BottleCheck | Kiểm tra chất lượng chai nước');root.geometry('1280x820');root.minsize(1000,680);root.configure(bg=self.BG);root.protocol('WM_DELETE_WINDOW',self.close)
        try:root.state('zoomed')
        except tk.TclError:pass
        style=ttk.Style(root);style.theme_use('clam');style.configure('.',font=('Segoe UI',10));style.configure('Treeview',rowheight=28,background='white',fieldbackground='white',foreground=self.INK,borderwidth=0);style.configure('Treeview.Heading',font=('Segoe UI',10,'bold'),background='#e5edf5',foreground=self.INK,relief='flat');style.map('Treeview',background=[('selected','#dceaff')],foreground=[('selected',self.INK)])
        self.model=tk.StringVar(value='Custom CNN V3-B');self.brand=tk.StringVar(value='Dasani');self.mode=tk.StringVar(value=list(MODES)[2]);self.conf=tk.DoubleVar(value=.55);self.camera=tk.StringVar(value='0');self.status=tk.StringVar(value='Sẵn sàng • Chọn nguồn ảnh để bắt đầu');self.scope=tk.StringVar();self.source=tk.StringVar(value='Chưa chọn nguồn')
        head=tk.Frame(root,bg=self.NAVY);head.pack(fill='x');left=tk.Frame(head,bg=self.NAVY);left.pack(side='left',padx=18,pady=6)
        tk.Label(left,text='BottleCheck',font=('Segoe UI',20,'bold'),bg=self.NAVY,fg='white').pack(anchor='w');tk.Label(left,text='HỆ THỐNG PHÁT HIỆN VÀ PHÂN LOẠI LỖI CHAI NƯỚC',font=('Segoe UI',10),bg=self.NAVY,fg='#b7cde5').pack(anchor='w')
        tk.Label(head,text='Nguyễn Xuân Nhật',font=('Segoe UI',12,'bold'),bg=self.NAVY,fg='white',justify='right').pack(side='right',padx=24)
        body=tk.Frame(root,bg=self.BG);body.pack(fill='both',expand=True,padx=12,pady=6);body.columnconfigure(1,weight=1);body.rowconfigure(0,weight=1)
        side=tk.Frame(body,bg=self.WHITE,width=265,padx=14,pady=8);side.grid(row=0,column=0,sticky='ns',padx=(0,12));side.grid_propagate(False);side.pack_propagate(False)
        def label(t,**kw):return tk.Label(side,text=t,bg=self.WHITE,fg=self.INK,font=('Segoe UI',10),**kw)
        def section(t):tk.Label(side,text=t,bg=self.WHITE,fg=self.INK,font=('Segoe UI',12,'bold')).pack(anchor='w',pady=(4,2))
        def button(t,fn,bg=self.BLUE,fg='white'):
            b=tk.Button(side,text=t,command=fn,bg=bg,fg=fg,activebackground='#dceaff',activeforeground=self.INK,relief='flat',font=('Segoe UI',11,'bold'),cursor='hand2',pady=2);b.pack(fill='x',pady=2);return b
        section('01  Nguồn dữ liệu');button('Mở webcam',self.webcam);button('Chọn hình ảnh',self.image,'#e7effa',self.INK);button('Chọn video',self.video,'#e7effa',self.INK)
        cam=tk.Frame(side,bg=self.WHITE);cam.pack(fill='x',pady=2);tk.Label(cam,text='Camera ID',bg=self.WHITE,fg=self.MUTED).pack(side='left');ttk.Entry(cam,textvariable=self.camera,width=5).pack(side='right')
        section('02  Chức năng kiểm tra')
        for text in MODES:
            ttk.Radiobutton(side,text=text,value=text,variable=self.mode,command=self.refresh).pack(anchor='w',pady=1)
        self.config_controls=[]
        for t,var,vals in [('Mô hình phân loại',self.model,['Custom CNN V3-B','MobileNetV3-Small']),('Thương hiệu chai',self.brand,['Dasani','Vivant','Loại khác'])]:
            label(t).pack(anchor='w',pady=(1,1));c=ttk.Combobox(side,textvariable=var,values=vals,state='readonly');c.pack(fill='x');c.bind('<<ComboboxSelected>>',self.refresh);self.config_controls.append(c)
        label('Ngưỡng phát hiện YOLO').pack(anchor='w');ttk.Spinbox(side,from_=.25,to=.95,increment=.05,textvariable=self.conf,width=7).pack(fill='x',pady=2);button('Áp dụng cấu hình',self.refresh,'#e7effa',self.INK)
        section('03  Điều khiển');button('Dừng / giữ khung hình',self.stop,'#fee2e2','#a61b29');button('Lưu ảnh kết quả',self.save,'#e0f3e9','#176644')
        main=tk.Frame(body,bg=self.BG);main.grid(row=0,column=1,sticky='nsew');main.columnconfigure(0,weight=1);main.rowconfigure(2,weight=1)
        stats=tk.Frame(main,bg=self.BG);stats.grid(row=0,column=0,sticky='ew');self.metrics={}
        for j,(key,txt,col) in enumerate([('total','Số chai',self.INK),('PASS','Đạt','#14804a'),('FAIL','Có lỗi','#c2293b'),('UNKNOWN','Chưa rõ','#b76a09'),('fps','FPS xử lý',self.BLUE)]):
            stats.columnconfigure(j,weight=1,uniform='stats');card=tk.Frame(stats,bg=self.WHITE,padx=10,pady=3);card.grid(row=0,column=j,sticky='ew',padx=(0,6 if j<4 else 0));tk.Label(card,text=txt,bg=self.WHITE,fg=self.MUTED,font=('Segoe UI',10)).pack(anchor='w');v=tk.StringVar(value='—');self.metrics[key]=v;tk.Label(card,textvariable=v,bg=self.WHITE,fg=col,font=('Segoe UI',20,'bold')).pack(anchor='w')
        title=tk.Frame(main,bg=self.WHITE,padx=12,pady=7);title.grid(row=1,column=0,sticky='ew',pady=(5,0));tk.Label(title,text='KHUNG HÌNH KIỂM TRA',bg=self.WHITE,fg=self.INK,font=('Segoe UI',11,'bold')).pack(side='left');tk.Label(title,textvariable=self.source,bg=self.WHITE,fg=self.MUTED,font=('Segoe UI',10)).pack(side='right')
        self.preview_host=tk.Frame(main,bg='#101e2d');self.preview_host.grid(row=2,column=0,sticky='nsew');self.preview_host.grid_propagate(False)
        self.preview=tk.Label(self.preview_host,bg='#101e2d',fg='#b6c9dc',text='Chưa có hình ảnh\n\nChọn webcam, hình ảnh hoặc video ở bên trái',font=('Segoe UI',15),anchor='center');self.preview.place(relx=0,rely=0,relwidth=1,relheight=1);self.preview_host.bind('<Configure>',self.on_resize)
        panel=tk.Frame(main,bg=self.WHITE,padx=10,pady=4);self.result_panel=panel;self.expanded=False;panel.grid(row=3,column=0,sticky='ew',pady=(5,0));tk.Label(panel,text='CHI TIẾT TỪNG CHAI',bg=self.WHITE,fg=self.INK,font=('Segoe UI',11,'bold')).pack(anchor='w',pady=(0,5))
        tf=tk.Frame(panel,bg=self.WHITE);tf.pack(fill='x');self.table=ttk.Treeview(tf,columns=('id','status','defects','fill','confidence'),show='headings',height=3);scroll=ttk.Scrollbar(tf,orient='vertical',command=self.table.yview);self.table.configure(yscrollcommand=scroll.set);scroll.pack(side='right',fill='y');self.table.pack(side='left',fill='x',expand=True)
        for k,n,width in [('id','Chai',50),('status','Kết quả',105),('defects','Lỗi bao bì',220),('fill','Mực nước',130),('confidence','Tin cậy YOLO',110)]:self.table.heading(k,text=n);self.table.column(k,width=width,minwidth=45,stretch=k=='defects',anchor='w' if k=='defects' else 'center')
        for key,fg in [('PASS','#14804a'),('FAIL','#c2293b'),('UNKNOWN','#a45e0c')]:self.table.tag_configure(key,foreground=fg)
        self.expand_button=tk.Button(title,text='Mở rộng camera',command=self.toggle_preview,bg='#e7effa',fg=self.INK,relief='flat',cursor='hand2',padx=8);self.expand_button.pack(side='right',padx=10);root.bind('<F11>',self.toggle_preview)
        self.table.bind('<<TreeviewSelect>>',self.detail);self.reasons={};self.detail_text=tk.StringVar(value='Chọn một dòng để xem lý do kiểm tra mực nước.');tk.Label(panel,textvariable=self.detail_text,bg=self.WHITE,fg=self.MUTED,anchor='w',font=('Segoe UI',9)).pack(fill='x',pady=(5,0))
        tk.Label(root,textvariable=self.scope,bg=self.BG,fg=self.MUTED,font=('Segoe UI',9),anchor='w').pack(fill='x',padx=16);footer=tk.Frame(root,bg=self.NAVY);footer.pack(fill='x',side='bottom');tk.Label(footer,textvariable=self.status,bg=self.NAVY,fg='white',font=('Segoe UI',10),anchor='w').pack(side='left',padx=16,pady=6);tk.Label(footer,text='YOLOv8n  /  CNN  /  OpenCV V5',bg=self.NAVY,fg='#b7cde5',font=('Segoe UI',9)).pack(side='right',padx=16);self.update_scope()
    def toggle_preview(self,event=None):
        self.expanded=not self.expanded
        if self.expanded:self.result_panel.grid_remove()
        else:self.result_panel.grid()
        self.expand_button.configure(text='Hiện bảng kết quả' if self.expanded else 'Mở rộng camera')
        self.root.update_idletasks();self.render()

    def update_scope(self):
        mode=MODES[self.mode.get()]
        self.config_controls[0].configure(state='disabled' if mode=='fill' else 'readonly')
        self.config_controls[1].configure(state='readonly')
        desc={'packaging':'Chỉ kiểm tra bao bì • Mọi thương hiệu • Không xác nhận mực nước','fill':'Chỉ kiểm tra mực nước V5 • Không xác nhận bao bì • Chai cùng thương hiệu, nguyên dạng','combined':'Kiểm tra tổng hợp • V5 thực nghiệm • Cùng thương hiệu trong khung hình'}
        if self.brand.get()=='Loại khác' and mode!='packaging':
            desc[mode]='Loại khác: chưa hiệu chỉnh mực nước → UNKNOWN; lỗi bao bì vẫn được kiểm tra nếu chọn tổng hợp.'
        self.scope.set(desc[mode]+'  |  Thống kê theo khung hình; không phát hiện chai không có nghĩa là đạt.')
        self.table.configure(displaycolumns=('id','status','defects','confidence') if mode=='packaging' else ('id','status','fill','confidence') if mode=='fill' else ('id','status','defects','fill','confidence'))

    def detail(self,event=None):
        sel=self.table.selection()
        if sel:self.detail_text.set(self.reasons.get(sel[0],''))
    def on_resize(self,event=None):
        if self.resize_job is not None:self.root.after_cancel(self.resize_job)
        self.resize_job=self.root.after(80,self.render)
    def render(self):
        self.resize_job=None
        if self.view is None:return
        im=Image.fromarray(cv2.cvtColor(self.view,cv2.COLOR_BGR2RGB));w=max(1,self.preview_host.winfo_width()-4);h=max(1,self.preview_host.winfo_height()-4);scale=min(w/im.width,h/im.height);im=im.resize((max(1,int(im.width*scale)),max(1,int(im.height*scale))),Image.Resampling.BILINEAR);self.photo=ImageTk.PhotoImage(im);self.preview.configure(image=self.photo,text='')
    def process(self,frame):
        start=time.perf_counter();conf=float(self.conf.get())
        if not .25<=conf<=.95:raise ValueError('Ngưỡng YOLO phải nằm trong khoảng 0.25–0.95')
        self.frame=frame.copy();self.view,rows=inspect(self.det,self.models,self.cfg,frame,'custom' if self.model.get().startswith('Custom') else 'mobilenet',self.brand.get().lower(),MODES[self.mode.get()],conf)
        elapsed=time.perf_counter()-start;self.metrics['total'].set(str(len(rows)));self.metrics['fps'].set(f'{1/max(elapsed,1e-6):.1f}')
        for s in ('PASS','FAIL','UNKNOWN'):self.metrics[s].set(str(sum(r[1]==s for r in rows)))
        self.update_scope();self.table.delete(*self.table.get_children());self.reasons={};self.detail_text.set('Chọn một dòng để xem lý do kiểm tra mực nước.')
        vi={'PASS':'Đạt','FAIL':'Có lỗi','UNKNOWN':'Chưa rõ','NORMAL':'Bình thường','NO CAP':'Thiếu nắp','NO LABEL':'Thiếu nhãn','DAMAGED':'Biến dạng','normal_fill':'Đủ nước','underfilled':'Thiếu nước','overfilled':'Thừa nước','DISABLED':'Không kiểm tra'}
        reasons={'module disabled':'Không kiểm tra mực nước trong chế độ này','competing lines':'Có nhiều đường mặt nước cạnh tranh','weak waterline evidence':'Bằng chứng mặt nước chưa đủ','invalid crop geometry':'Vùng chai không phù hợp','uncalibrated brand':'Loại chai chưa được hiệu chỉnh mực nước; không thể kết luận','supervised classical row ranker; not volume measurement':'Đã xác định đường mặt nước tương đối; không đo thể tích','clipped/damaged ROI or module disabled':'Chai bị cắt, biến dạng hoặc module đã tắt'}
        for i,s,d,f,c,r in rows:
            item=self.table.insert('', 'end',values=(i,vi[s],', '.join(vi.get(x,x) for x in d.split(', ')),vi.get(f,f),f'{c:.0%}'),tags=(s,));self.reasons[item]=reasons.get(r,r)
        self.render();self.status.set('Đang kiểm tra • '+str(len(rows))+' chai' if rows else 'Không phát hiện chai phù hợp • Chưa có kết luận')
    def refresh(self,event=None):
        self.update_scope()
        if self.frame is not None:
            try:self.process(self.frame)
            except Exception as e:
                self.view=None;self.preview.configure(image='',text='Chưa có kết quả cho cấu hình mới');self.table.delete(*self.table.get_children())
                for v in self.metrics.values():v.set('—')
                messagebox.showerror('Lỗi',str(e))
    def stop(self):
        if self.job is not None:self.root.after_cancel(self.job);self.job=None
        if self.cap is not None:self.cap.release();self.cap=None
        self.status.set('Đã dừng • Giữ kết quả khung hình cuối' if self.view is not None else 'Sẵn sàng')
    def open_capture(self,source):
        self.stop();self.cap=cv2.VideoCapture(source,cv2.CAP_DSHOW) if isinstance(source,int) else cv2.VideoCapture(source)
        if not self.cap.isOpened():self.stop();messagebox.showerror('Lỗi','Không mở được nguồn');return
        self.source.set(f'Webcam {source}' if isinstance(source,int) else Path(source).name);self.tick()
    def tick(self):
        self.job=None
        if self.cap is None:return
        ok,frame=self.cap.read()
        if not ok:self.stop();return
        try:self.process(frame)
        except Exception as e:self.stop();messagebox.showerror('Lỗi suy luận',str(e));return
        self.job=self.root.after(1,self.tick)
    def webcam(self):
        try:self.open_capture(int(self.camera.get()))
        except ValueError:messagebox.showerror('Lỗi','Camera ID phải là số nguyên')
    def video(self):
        p=filedialog.askopenfilename(filetypes=[('Video','*.mp4 *.avi *.mov *.mkv'),('Tất cả','*.*')]);
        if p:self.open_capture(p)
    def image(self):
        p=filedialog.askopenfilename(filetypes=[('Hình ảnh','*.jpg *.jpeg *.png *.bmp'),('Tất cả','*.*')]);
        if p:
            self.stop();self.source.set(Path(p).name)
            try:self.process(pkg.read_image(Path(p)))
            except Exception as e:messagebox.showerror('Lỗi',str(e))
    def save(self):
        if self.view is None:messagebox.showinfo('Thông báo','Chưa có ảnh kết quả để lưu');return
        p=filedialog.asksaveasfilename(defaultextension='.jpg',filetypes=[('JPEG','*.jpg'),('PNG','*.png')]);
        if p:
            try:
                ok,data=cv2.imencode(Path(p).suffix,self.view)
                if not ok:raise ValueError('Không mã hóa được ảnh')
                data.tofile(p);self.status.set('Đã lưu: '+Path(p).name)
            except Exception as e:messagebox.showerror('Lỗi lưu ảnh',str(e))
    def close(self):self.stop();self.root.destroy()

def main():
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');a=p.parse_args()
    det,models=pkg.load_models();cfg=fill.load_config()
    if a.check:
        import numpy as np
        frame=np.zeros((480,640,3),dtype=np.uint8)
        for name in models:
            probs=pkg.classify(models[name][0],frame[:,200:400]);assert len(probs)==3
            print(name,'CNN OK',probs.tolist())
        print('YOLO OK:',len(pkg.boxes(det,frame)),'detections on blank image')
        for brand in ('dasani','vivant'):
            assert cfg['brands'][brand]['ordered']
            m=cfg['rankers'][brand]
            for key in ('mean','scale','coef'):
                assert len(m[key])==42 and np.isfinite(m[key]).all(), (brand,key)
            assert np.all(np.asarray(m['scale'])>0)
            assert np.isfinite(m['intercept'])
            result=fill.inspect_fill(frame[:,200:400],brand,cfg)
            assert result['state'] in ('UNKNOWN','normal_fill','underfilled','overfilled')
            print(brand,'Fill V5 inference OK:',result['state'])
        print('Fill config OK');print('MODEL SMOKE CHECK PASS (not accuracy test)');return
    root=tk.Tk();App(root,det,models,cfg);root.mainloop()
if __name__=='__main__':main()

