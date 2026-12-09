"""Tkinter harness. Worker threads do not touch Tk; events feed the main loop."""
import json
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from tkinter.scrolledtext import ScrolledText
import pandas as pd
from .pipeline import Settings,run,export
from .llm import LLMSettings,JSONProvider
from .data import load_prices,load_news,load_holdings,info

BG='#f1f4f9'; INK='#152a43'; BLUE='#245eea'


class Grid(ttk.Frame):
    def __init__(self,parent,height=8):
        super().__init__(parent)
        self.tree=ttk.Treeview(self,show='headings',height=height)
        y=ttk.Scrollbar(self,orient='vertical',command=self.tree.yview)
        x=ttk.Scrollbar(self,orient='horizontal',command=self.tree.xview)
        self.tree.configure(yscrollcommand=y.set,xscrollcommand=x.set)
        self.tree.grid(row=0,column=0,sticky='nsew');y.grid(row=0,column=1,sticky='ns');x.grid(row=1,column=0,sticky='ew')
        self.rowconfigure(0,weight=1);self.columnconfigure(0,weight=1)
        self.tree.tag_configure('odd',background='#f4f7fc')
    def show(self,data):
        self.tree.delete(*self.tree.get_children())
        f=data if isinstance(data,pd.DataFrame) else pd.DataFrame(data)
        self.tree['columns']=list(f.columns)
        for c in f:
            self.tree.heading(c,text=c.replace('_',' ').title())
            self.tree.column(c,width=340 if c in ('reason','model') else 145,minwidth=80,stretch=False)
        for i,row in enumerate(f.itertuples(index=False,name=None)):
            values=['N/A' if isinstance(v,float) and pd.isna(v) else f'{v:.6f}' if isinstance(v,float) else str(v) for v in row]
            self.tree.insert('','end',values=values,tags=('odd',) if i%2 else ())


class App:
    def __init__(self,root):
        self.root=root;self.queue=queue.Queue();self.result=None;self.busy=False;self.dirty=False
        self.controls=[];self.losses=[];self.sentiment_rows=[];self.paths={};self.previews={}
        root.title('StockLab | CS 4200 Assignment 3');root.geometry('1420x930');root.minsize(1080,780);root.configure(bg=BG)
        style=ttk.Style(root);style.theme_use('clam')
        style.configure('.',background='white',foreground=INK,font=('Helvetica',10))
        style.configure('TFrame',background='white')
        style.configure('TLabel',background='white')
        style.configure('TButton',background='#edf2fa',bordercolor='#d4deed',lightcolor='#edf2fa',darkcolor='#edf2fa')
        style.map('TButton',background=[('active','#dce7fa')])
        style.configure('TNotebook',background=BG,borderwidth=0)
        style.configure('TNotebook.Tab',background='#e6edf7',borderwidth=0)
        style.map('TNotebook.Tab',background=[('selected','white')],foreground=[('selected',BLUE)])
        style.configure('Treeview.Heading',background='#e9eff8',foreground=INK)
        style.configure('TScrollbar',background='#dae3ef',troughcolor='#f4f7fc',bordercolor='#f4f7fc')
        style.configure('TButton',padding=8);style.configure('TEntry',padding=6)
        style.configure('Treeview',rowheight=29,font=('Helvetica',10))
        style.configure('Treeview.Heading',font=('Helvetica',10,'bold'),padding=7)
        style.configure('TNotebook.Tab',padding=(12,10))
        style.configure('Accent.TButton',background=BLUE,foreground='white',font=('Helvetica',11,'bold'))
        style.map('Accent.TButton',background=[('active','#164bc9'),('disabled','#a5b7dc')])
        header=tk.Frame(root,bg=INK,padx=24,pady=17);header.pack(fill='x')
        tk.Label(header,text='STOCKLAB',font=('Helvetica',22,'bold'),bg=INK,fg='white').pack(side='left')
        tk.Label(header,text='Numbers in code. Language in the LLM.',font=('Helvetica',11),bg=INK,fg='#bbcee9').pack(side='left',padx=24)
        self.export_btn=ttk.Button(header,text='Export completed run',command=self.save,state='disabled');self.export_btn.pack(side='right')
        self.status=tk.StringVar(value='Load inputs or select the bundled demo. LLM is off by default.')
        ttk.Label(root,textvariable=self.status,padding=(18,10),wraplength=1350).pack(side='bottom',fill='x')
        body=tk.Frame(root,bg=BG,padx=16,pady=16);body.pack(fill='both',expand=True)
        sidebar=tk.Frame(body,bg='white',width=300);sidebar.pack(side='left',fill='y');sidebar.pack_propagate(False)
        footer=tk.Frame(sidebar,bg='white',padx=14,pady=12);footer.pack(side='bottom',fill='x')
        self.run_btn=ttk.Button(footer,text='Run complete pipeline',style='Accent.TButton',command=self.start);self.run_btn.pack(fill='x')
        self.progress=ttk.Progressbar(footer,mode='indeterminate');self.progress.pack(fill='x',pady=(8,0))
        canvas=tk.Canvas(sidebar,bg='white',highlightthickness=0)
        sb=ttk.Scrollbar(sidebar,orient='vertical',command=canvas.yview);sb.pack(side='right',fill='y')
        canvas.pack(fill='both',expand=True);canvas.configure(yscrollcommand=sb.set)
        form=tk.Frame(canvas,bg='white',padx=14,pady=14);win=canvas.create_window((0,0),window=form,anchor='nw')
        form.bind('<Configure>',lambda e:canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>',lambda e:canvas.itemconfigure(win,width=e.width))
        def scroll(e):
            w=root.winfo_containing(e.x_root,e.y_root)
            while w:
                if w==canvas:
                    canvas.yview_scroll(-3 if getattr(e,'delta',0)>0 or getattr(e,'num',0)==4 else 3,'units');return 'break'
                w=getattr(w,'master',None)
        events=('<Button-4>','<Button-5>') if root.tk.call('tk','windowingsystem')=='x11' else ('<MouseWheel>',)
        for event in events:root.bind_all(event,scroll,add='+')
        self.file_labels={}
        for key,title in [('prices','Load price history'),('news','Load dated headlines'),('holdings','Load holdings (optional)')]:
            btn=ttk.Button(form,text=title,command=lambda k=key:self.choose(k));btn.pack(fill='x',pady=(4,0));self.controls.append(btn)
            var=tk.StringVar(value='Not loaded' if key!='holdings' else 'Default: no current holdings')
            ttk.Label(form,textvariable=var,wraplength=245).pack(anchor='w',pady=(2,9));self.file_labels[key]=var
        btn=ttk.Button(form,text='Use bundled offline demo',command=self.demo);btn.pack(fill='x',pady=(0,14));self.controls.append(btn)
        self.vars={}
        for key,title,default in [('validation_start','Validation starts','2022-01-03'),('test_start','Test starts','2023-01-02'),
          ('hidden','Hidden layers (comma separated)','32,16'),('learning_rate','Learning rate','0.001'),('epochs','Max epochs per ANN','60'),('patience','Early-stop patience','10'),('max_llm_calls','Max sentiment API calls','500'),
          ('sentiment_weight','Sentiment input weight (0 to 1)','1.0'),('top_n','Stocks to pick','5'),('cash','Available cash ($)','10000'),('fee','Flat fee per order ($)','2.00')]:
            ttk.Label(form,text=title).pack(anchor='w',pady=(8,3))
            var=tk.StringVar(value=default);entry=ttk.Entry(form,textvariable=var);entry.pack(fill='x')
            self.vars[key]=var;self.controls.append(entry);var.trace_add('write',self.changed)
        self.enabled=tk.BooleanVar(value=False)
        check=ttk.Checkbutton(form,text='Enable LLM API calls',variable=self.enabled,command=self.changed);check.pack(anchor='w',pady=(16,8));self.controls.append(check)
        defaults=LLMSettings.from_env();self.provider_vars={}
        for key,title,value in [('base_url','API base URL',defaults.base_url),('model','Model (or LLM_MODEL)',defaults.model),('api_key','API key (or LLM_API_KEY)',defaults.api_key)]:
            ttk.Label(form,text=title).pack(anchor='w',pady=(8,3));var=tk.StringVar(value=value)
            entry=ttk.Entry(form,textvariable=var,show='*' if key=='api_key' else '');entry.pack(fill='x')
            self.provider_vars[key]=var;self.controls.append(entry)
        ttk.Label(form,text='Keys are never saved in exports.\nHistorical sentiment uses API calls up to the limit; cached prompts are reused.\nLLM off makes no network calls.',wraplength=245).pack(anchor='w',pady=12)
        main=ttk.Frame(body);main.pack(side='left',fill='both',expand=True,padx=(16,0))
        self.tabs=ttk.Notebook(main);self.tabs.pack(fill='both',expand=True)
        data=self.tab('1. Data & splits')
        self.input_text=self.text(data,12);self.input_text.pack(fill='x')
        ttk.Label(data,text='20-session purge before EACH next split; label end dates must precede the next boundary.',wraplength=900).pack(anchor='w',pady=12)
        self.splits=Grid(data);self.splits.pack(fill='both',expand=True)
        training=self.tab('2. Training')
        ttk.Label(training,text='Normalization fitted on TRAIN ONLY. Zero-variance features use divisor 1.').pack(anchor='w',pady=(0,8))
        self.scaler=Grid(training,height=6);self.scaler.pack(fill='x')
        self.loss_note=tk.StringVar(value='Train and validation MSE will update each epoch (original return units).')
        ttk.Label(training,textvariable=self.loss_note,wraplength=900).pack(anchor='w',pady=10)
        self.chart=tk.Canvas(training,height=200,bg='white',highlightthickness=0);self.chart.pack(fill='both',expand=True)
        self.chart.bind('<Configure>',lambda e:self.draw())
        comparison=self.tab('3. Compare')
        self.interpretation=tk.StringVar(value='Direction accuracy compares all models. Return errors apply only to regressors (forest is your original classifier).')
        ttk.Label(comparison,textvariable=self.interpretation,wraplength=900,padding=10).pack(fill='x')
        self.compare=Grid(comparison);self.compare.pack(fill='both',expand=True)
        signals=self.tab('4. Signals')
        ttk.Label(signals,text='Rank by ANN expected return. Sentiment is input #7, standardized on training rows then multiplied by the selected weight.',wraplength=900).pack(anchor='w',pady=(0,12))
        self.ranking=Grid(signals);self.ranking.pack(fill='both',expand=True)
        portfolio=self.tab('5. Portfolio')
        self.budget=tk.StringVar(value='Equal-dollar allocation with a conservative fee reserve; whole shares only.')
        ttk.Label(portfolio,textvariable=self.budget,wraplength=900,padding=10).pack(fill='x')
        self.portfolio=Grid(portfolio);self.portfolio.pack(fill='both',expand=True)
        trades=self.tab('6. Trades')
        self.plan_info=tk.StringVar(value='Your Assignment 1 A* planner: lots 1/10/100, a fee for each trade, and nonnegative cash at every step.')
        ttk.Label(trades,textvariable=self.plan_info,wraplength=900,padding=10).pack(fill='x')
        self.trades=Grid(trades);self.trades.pack(fill='both',expand=True)
        explanation=self.tab('7. Explanation')
        ttk.Label(explanation,text='Constrained LLM wording. Every financial number is inserted by code from the validated plan.').pack(anchor='w')
        self.explanation=self.text(explanation,9);self.explanation.pack(fill='x',pady=10)
        ttk.Label(explanation,text='Exact system + user prompt sent to the explanation provider (no API key)').pack(anchor='w')
        self.prompt=self.text(explanation,12);self.prompt.pack(fill='both',expand=True,pady=(8,0))
        self.set_text(self.input_text,'Choose a price CSV and a dated headline CSV, or use the bundled synthetic demo.\n\n'
           'Price: date,ticker,price,volume\nNews: published_at,ticker,headline\nHoldings: ticker,shares (optional)\n\n'
           'No news is sent unless the LLM toggle is on. Only headlines dated before the ranking date are eligible.')
        root.protocol('WM_DELETE_WINDOW',self.close);self.closed=False;self.after=root.after(80,self.poll)

    def tab(self,title):
        f=ttk.Frame(self.tabs,padding=16);self.tabs.add(f,text=title);return f
    def text(self,parent,height):return ScrolledText(parent,height=height,wrap='word',font=('Helvetica',11),relief='flat',padx=12,pady=10)
    def set_text(self,widget,value):
        widget.configure(state='normal');widget.delete('1.0','end');widget.insert('1.0',value);widget.configure(state='disabled')
    def changed(self,*_):
        if self.result:
            self.dirty=True;self.export_btn.configure(state='disabled');self.status.set('Settings changed. Rerun before exporting; displayed results belong to the previous run.')
    def choose(self,key):
        if self.busy:return
        path=filedialog.askopenfilename(filetypes=[('CSV or TSV','*.csv *.tsv *.txt'),('All','*')])
        if not path:return
        def work():
            if key=='prices':f,w=load_prices(path);preview={**info(f,'date'),'warnings':w}
            elif key=='news':f=load_news(path);preview=info(f,'published_at')
            else:preview=load_holdings(path)
            return 'loaded',(key,path,preview)
        self.worker(work)
    def demo(self):
        if self.busy:return
        folder=Path(__file__).resolve().parent.parent/'data'
        self.paths={'prices':str(folder/'demo_prices.csv'),'news':str(folder/'demo_news.csv'),'holdings':str(folder/'demo_holdings.csv')}
        for key,path in self.paths.items():self.file_labels[key].set(Path(path).name)
        self.changed()
        def work():
            p,w=load_prices(self.paths['prices']);n=load_news(self.paths['news']);h=load_holdings(self.paths['holdings'])
            return 'preview',{'prices':info(p,'date'),'news':info(n,'published_at'),'holdings':h,'note':'SYNTHETIC DEMO. Not evidence of market skill.'}
        self.worker(work)
    def settings(self):
        v={k:x.get().strip() for k,x in self.vars.items()}
        try:
            s=Settings(validation_start=v['validation_start'],test_start=v['test_start'],
              hidden=tuple(int(x.strip()) for x in v['hidden'].split(',')),learning_rate=float(v['learning_rate']),epochs=int(v['epochs']),patience=int(v['patience']),max_llm_calls=int(v['max_llm_calls']),
              sentiment_weight=float(v['sentiment_weight']),top_n=int(v['top_n']),cash=v['cash'],fee=v['fee'],llm_enabled=self.enabled.get())
            s.validate();return s
        except Exception as exc:raise ValueError('Check settings: '+str(exc)) from exc
    def start(self):
        if self.busy:return
        try:
            if not all(k in self.paths for k in ['prices','news']):raise ValueError('Load both prices and dated news, or use the demo.')
            settings=self.settings()
        except Exception as exc:self.status.set(str(exc));return
        provider=JSONProvider(LLMSettings(**{k:v.get() for k,v in self.provider_vars.items()})) if settings.llm_enabled else None
        self.losses=[];self.sentiment_rows=[];self.result=None;self.dirty=False
        self.draw()
        self.status.set('Starting pipeline…')
        for grid in [self.splits,self.scaler,self.compare,self.ranking,self.portfolio,self.trades]:grid.show(pd.DataFrame())
        self.set_text(self.explanation,'Waiting for a finished, validated plan.');self.set_text(self.prompt,'')
        self.tabs.select(1)
        self.worker(lambda:('result',run(self.paths['prices'],self.paths['news'],self.paths.get('holdings'),settings,provider,
                                      lambda kind,value:self.queue.put((kind,value)))))
    def worker(self,fn):
        self.busy=True;self.progress.start(10);self.run_btn.configure(state='disabled');self.export_btn.configure(state='disabled')
        for c in self.controls:c.configure(state='disabled')
        def task():
            try:self.queue.put(fn())
            except Exception as exc:self.queue.put(('error',str(exc)))
        threading.Thread(target=task,daemon=True).start()
    def finish(self):
        self.busy=False;self.progress.stop();self.progress['value']=0;self.run_btn.configure(state='normal')
        for c in self.controls:c.configure(state='normal')
        self.export_btn.configure(state='normal' if self.result and not self.dirty else 'disabled')
    def poll(self):
        if self.closed:return
        try:
            for _ in range(40):
                kind,value=self.queue.get_nowait()
                if kind=='status':self.status.set(value)
                elif kind=='inputs':self.set_text(self.input_text,json.dumps(value,indent=2))
                elif kind=='splits':self.splits.show(value)
                elif kind=='normalization':self.scaler.show(value)
                elif kind=='loss':
                    self.losses.append(value);self.loss_note.set(f'{value.get("model","ANN")}: Epoch {value["epoch"]}: train MSE {value["train_mse"]:.7f} | validation MSE {value["validation_mse"]:.7f}');self.draw()
                elif kind=='comparison':self.compare.show(value)
                elif kind=='sentiment':self.sentiment_rows.append(value);self.ranking.show(self.sentiment_rows)
                elif kind=='ranking':self.ranking.show(value)
                elif kind=='portfolio':self.portfolio.show(value)
                elif kind=='plan':
                    self.trades.show(value['orders']);self.plan_info.set(f'Total fee ${value["fee_total"]} | Final cash ${value["cash_final"]} | {value["cost_model"]}')
                elif kind=='explanation':self.set_text(self.explanation,value['text']);self.set_text(self.prompt,value['system']+'\n\n'+value['prompt'])
                elif kind=='loaded':
                    self.finish();key,path,preview=value;self.paths[key]=path;self.file_labels[key].set(Path(path).name);self.previews[key]=preview
                    self.set_text(self.input_text,json.dumps(self.previews,indent=2));self.changed();self.status.set('Input loaded and validated.');self.tabs.select(0)
                elif kind=='preview':self.finish();self.previews=value;self.set_text(self.input_text,json.dumps(value,indent=2));self.status.set('Synthetic demo loaded. Ready to run.');self.tabs.select(0)
                elif kind=='result':
                    self.result=value;self.finish();self.interpretation.set(value['interpretation'])
                    self.budget.set(json.dumps(value['budget'])+' | Actual fees $'+value['plan']['fee_total']+' | Cash left $'+value['plan']['cash_final'])
                    self.loss_note.set(self.loss_note.get()+f' | Restored best validation epoch {value["best_epoch"]}. Target scaling: {value["target_normalization"]}')
                    warnings='\n'.join(value['warnings'])+'\nSentiment coverage: '+json.dumps(value['sentiment_coverage'])
                    self.set_text(self.input_text,json.dumps(value['input_info'],indent=2)+'\n\nWarnings:\n'+(warnings or 'None'))
                    self.status.set('Complete. '+value['interpretation']+(' Warnings are shown in Data & splits.' if value['warnings'] else ''));self.tabs.select(2)
                elif kind=='exported':self.finish();self.status.set('Export completed: '+value)
                elif kind=='error':self.finish();self.status.set('Could not complete: '+value)
        except queue.Empty:pass
        self.after=self.root.after(80,self.poll)
    def draw(self):
        c=self.chart;c.delete('all')
        if not self.losses:return
        w=max(300,c.winfo_width());h=max(160,c.winfo_height());left=75;top=25;bottom=h-35
        active=self.losses[-1].get('model')
        visible=[r for r in self.losses if r.get('model')==active]
        maximum=max(max(r['train_mse'],r['validation_mse']) for r in visible) or 1
        c.create_line(left,top,left,bottom,w-20,bottom,fill='#8a99af')
        c.create_text(8,top,anchor='w',text=f'{maximum:.5f}',fill=INK);c.create_text(38,bottom,text='0',fill=INK)
        c.create_text(w/2,h-12,text='Epoch (MSE on original fractional returns)',fill=INK)
        for key,color,title in [('train_mse',BLUE,'Train'),('validation_mse','#dc7d1a','Validation')]:
            points=[]
            for i,r in enumerate(visible):points.extend([left+(w-left-24)*i/max(1,len(visible)-1),bottom-(bottom-top)*r[key]/maximum])
            if len(points)>2:c.create_line(*points,fill=color,width=2)
            else:c.create_oval(points[0]-2,points[1]-2,points[0]+2,points[1]+2,fill=color)
            c.create_text(w-100,12 if key=='train_mse' else 28,text=title,fill=color)
    def save(self):
        if self.busy or not self.result or self.dirty:return
        folder=filedialog.askdirectory(title='Choose export folder')
        if not folder:return
        if any(Path(folder).iterdir()) and not messagebox.askyesno('Export into nonempty folder?','Matching export filenames will be replaced. Continue?'):return
        result=self.result
        def task():export(result,folder);return 'exported',folder
        self.worker(task)
    def close(self):
        if self.busy and not messagebox.askyesno('Work in progress','Close and stop the current operation?'):return
        self.closed=True;self.root.after_cancel(self.after);self.root.destroy()


def launch():
    root=tk.Tk();App(root);root.mainloop()
