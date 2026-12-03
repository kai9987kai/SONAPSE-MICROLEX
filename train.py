"""Train a tied-embedding GRU and compare matched quantizers on identical weights."""
import argparse,json,time
from pathlib import Path
from campaign import Parts,r,parts,score
from microlex import section,encode,load
import torch
from torch import nn
from torch.nn import functional as F

class GRU(nn.Module):
    def __init__(self,vocab,width):
        super().__init__()
        self.embedding=nn.Embedding(vocab,width)
        self.gru=nn.GRU(width,width,batch_first=True)
    def forward(self,tokens):
        states,_=self.gru(self.embedding(tokens))
        return F.linear(states,self.embedding.weight)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=400)
    parser.add_argument('--seed',type=int,default=23)
    args=parser.parse_args()
    torch.manual_seed(args.seed)
    vocab=json.loads((parts/'vocab-frozen.json').read_text())
    lex=Parts(vocab)
    x,y=r.encode(r.load('.cache/data/fit.parquet'),lex)
    dev=r.encode(r.load('.cache/data/dev.parquet'),lex)
    model=GRU(len(vocab),40)
    trainer=torch.optim.AdamW(model.parameters(),lr=.003)
    curve=[]; start=time.monotonic()
    for i in range(args.steps):
        ix=torch.randint(len(x),(12,))
        pred=model(x[ix])
        loss=F.cross_entropy(pred.flatten(0,1),y[ix].flatten())
        trainer.zero_grad();loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1)
        trainer.step()
        if (i+1)%50==0:curve.append([i+1,loss.item()])
    cfg=dict(architecture='tied-gru-v1',width=40,context=64,vocab=vocab)
    original={k:v.detach().numpy().copy() for k,v in model.state_dict().items()}
    results={}
    Path('exports').mkdir(exist_ok=True)
    for name,bits,g in [('matrix4',4,100000),('row4',4,1),('group4',4,8),('int8',8,100000)]:
        path=Path('exports')/f'gru-{args.seed}-{name}.microlex'
        path.write_bytes(encode(cfg,{k:section(w,bits,g) for k,w in original.items()}))
        _,weights,account=load(path)
        results[name]=dict(bytes=account['total'],validation=score(model,weights,dev))
    Path('reports').mkdir(exist_ok=True)
    Path(f'reports/gru-{args.seed}.json').write_text(json.dumps(dict(seed=args.seed,steps=args.steps,
        training_curve=curve,seconds=time.monotonic()-start,results=results),indent=2))
    print(results)
if __name__=='__main__':main()
