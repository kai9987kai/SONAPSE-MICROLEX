"""Run compression pilot on pinned Rayling assets, selecting only on fit dialogues."""
import sys,json,math,platform,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from microlex import section,encode,decode
parent=Path('.cache/public/pleccative/rayling')
parts=parent/'wordparts'
sys.path[:0]=[str(parts.resolve()),str(parent.resolve())]
from wordparts import Parts,r
from rowpack import read
torch.set_num_threads(2)

def score(model,weights,xy):
    model.load_state_dict({k:torch.tensor(v) for k,v in weights.items()})
    x,y=xy
    total=0.; hits=0
    with torch.inference_mode():
        for a,b in zip(x.split(12),y.split(12)):
            logits=model(a)[b!=-100]; labels=b[b!=-100]
            total+=F.cross_entropy(logits,labels,reduction='sum').item()
            hits+=(logits.argmax(1)==labels).sum().item()
    n=int((y!=-100).sum())
    return dict(targets=n,bits_per_target=total/(math.log(2)*n),top1=hits/n)

def main():
    start=time.monotonic()
    vocab,int8=read(parts)
    _,row=read(parts/'row4')
    cfg=dict(architecture='rayling-wordparts-v1',width=72,heads=3,blocks=2,context=64,vocab=vocab)
    lex=Parts(vocab)
    model=r.Model(len(vocab)).eval()
    cal=r.encode(r.load('.cache/data/fit.parquet')[:24],lex)
    dev=r.encode(r.load('.cache/data/dev.parquet'),lex)
    src=json.loads((parts/'row4/model.json').read_text())['weights']
    raw=(parts/'row4/weights.bin').read_bytes()
    sections={k:([sh,4 if typ=='q4' else 32,1 if typ=='q4' else 0],raw[off:off+size])
              for k,(sh,typ,off,size,n) in src.items()}
    exports=Path('exports');exports.mkdir(exist_ok=True)
    results={}
    def record(name,blob):
        path=exports/(name+'.microlex')
        path.write_bytes(blob)
        _,w,account=decode(path.read_bytes())
        results[name]=dict(bytes=len(blob),validation=score(model,w,dev),accounting=account)
    def validation_candidate(items):
        blob=encode(cfg,items)
        return score(model,decode(blob)[1],cal)['bits_per_target'],len(blob)
    record('rayling-row4',encode(cfg,sections))
    results['upstream-int8']=dict(bytes=sum((parts/n).stat().st_size for n in ('weights.bin','model.json')),validation=score(model,int8,dev))
    base,base_size=validation_candidate(sections)
    options=[]
    for k,w in int8.items():
        if w.ndim!=2: continue
        for bits,group in [(8,1),(4,4)]:
            item=section(w,bits,group)
            loss,size=validation_candidate(dict(sections,**{k:item}))
            options.append((k,bits,group,loss,size,item))
    choices=[]
    current=base
    for k,b,g,loss,size,item in sorted(options,key=lambda o:(o[3]-base)/max(1,o[4]-base_size)):
        proposal=dict(sections,**{k:item})
        if len(encode(cfg,proposal))>147781:continue
        actual,cost=validation_candidate(proposal)
        if actual<current:
            current=actual;sections=proposal;choices.append([k,b,g,actual,cost])
    record('rayling-adaptive',encode(cfg,sections))
    result=dict(protocol='M01/M05/M06 exploratory',hardware=platform.platform(),torch=torch.__version__,
                calibration_dialogues=24,selection=choices,results=results,seconds=time.monotonic()-start)
    Path('reports').mkdir(exist_ok=True)
    Path('reports/compression.json').write_text(json.dumps(result,indent=2))
    for k,v in results.items():print(k,v['bytes'],v['validation'])
if __name__=='__main__':main()
