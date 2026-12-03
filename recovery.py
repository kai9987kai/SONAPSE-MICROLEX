"""Matched exploratory GRU recovery arms with a frozen local teacher."""
import argparse
import numpy as np
from train import GRU
from campaign import Path,parts,Parts,r,read,torch,F,score,json
from microlex import load,encode,section
from torch.func import functional_call

def fake_row(w):
    if w.ndim!=2:return w
    scale=(w.detach().abs().amax(1,keepdim=True)/7).clamp(min=2**-24).half().float()
    q=(w/scale).round().clamp(-7,7)*scale
    return w+(q-w).detach()

def export(cfg,model,path):
    weights={k:v.detach().numpy().copy() for k,v in model.state_dict().items()}
    path.write_bytes(encode(cfg,{k:section(w,4,1) for k,w in weights.items()}))
    return load(path)[1]

def main():
    cfg,initial,_=load('exports/gru-23-row4.microlex')
    vocab,teacher_weights=read(parts)
    assert cfg['vocab']==vocab
    cfg.pop('tensors')
    lex=Parts(vocab)
    x,y=r.encode(r.load('.cache/data/fit.parquet'),lex)
    dev=r.encode(r.load('.cache/data/dev.parquet'),lex)
    teacher=r.Model(len(vocab)).eval()
    teacher.load_state_dict({k:torch.tensor(v) for k,v in teacher_weights.items()})
    results={}
    for name,qat,kd in [('supervised',False,False),('qat',True,False),('distilled',False,True),('qat-distilled',True,True)]:
        student=GRU(len(vocab),cfg['width'])
        student.load_state_dict({k:torch.tensor(v) for k,v in initial.items()})
        opt=torch.optim.AdamW(student.parameters(),lr=.0008)
        rng=torch.Generator().manual_seed(408)
        for _ in range(80):
            ix=torch.randint(len(x),(8,),generator=rng)
            xx=x[ix];yy=y[ix];mask=yy!=-100
            p=functional_call(student,{k:fake_row(v) for k,v in student.named_parameters()},(xx,)) if qat else student(xx)
            p=p[mask]
            loss=F.cross_entropy(p,yy[mask])
            if kd:
                with torch.no_grad():soft=(teacher(xx)[mask]/2).softmax(-1)
                loss=.5*loss+2*F.kl_div((p/2).log_softmax(-1),soft,reduction='batchmean')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(student.parameters(),1);opt.step()
        path=Path('exports')/f'recovery-{name}.microlex'
        w=export(cfg,student,path)
        results[name]=dict(bytes=path.stat().st_size,validation=score(student,w,dev))
    Path('reports/recovery.json').write_text(json.dumps(dict(protocol='M04/M09',starting_package='gru-23-row4',
        updates=80,batch=8,sampler_seed=408,teacher='Rayling INT8 wordparts 59ddb22 CC0',results=results),indent=2))
if __name__=='__main__':main()
