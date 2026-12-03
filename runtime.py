"""Offline generation and package inspection. Requires only NumPy."""
import argparse,json,math,re
import numpy as np
from microlex import load

class Runtime:
    def __init__(self,path):
        self.meta,self.w,self.account=load(path)
        self.v=self.meta['vocab']
        self.ids={s:i for i,s in enumerate(self.v)}
    def tokenize(self,text):
        result=[]
        for word in re.findall(r'[a-z]+|[0-9]+|[^\w\s]|_',text.lower(),re.ASCII):
            parts=[];i=0
            while i<len(word):
                for j in range(len(word),i,-1):
                    token=self.ids.get(('##' if i else '')+word[i:j])
                    if token is not None:break
                else:parts=[4];break
                parts.append(token);i=j
            result.extend(parts)
        return result
    def logits(self,ids):
        w=self.w
        ids=ids[-self.meta['context']:]
        if self.meta['architecture']=='tied-gru-v1':
            h=np.zeros(self.meta['width'],dtype='f4')
            for x in w['embedding.weight'][ids]:
                a,b,c=np.split(w['gru.weight_ih_l0']@x+w['gru.bias_ih_l0'],3)
                d,e,f=np.split(w['gru.weight_hh_l0']@h+w['gru.bias_hh_l0'],3)
                reset=1/(1+np.exp(-(a+d)));update=1/(1+np.exp(-(b+e)))
                h=(1-update)*np.tanh(c+reset*f)+update*h
            return w['embedding.weight']@h
        if self.meta['architecture']!='rayling-wordparts-v1':raise ValueError('unknown architecture')
        def norm(x,k):
            return (x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1e-5)*w[k+'.weight']+w[k+'.bias']
        def linear(x,k):return x@w[k+'.weight'].T+w[k+'.bias']
        x=w['emb.weight'][ids]+w['pos'][:len(ids)]
        for i in range(self.meta['blocks']):
            k=f'blocks.{i}.'
            q,key,v=linear(norm(x,k+'n'),k+'qkv').reshape(len(x),3,3,-1).transpose(1,2,0,3)
            scores=q@key.swapaxes(-1,-2)/math.sqrt(q.shape[-1])
            scores[:,np.triu_indices(len(x),1)[0],np.triu_indices(len(x),1)[1]]=-np.inf
            probs=np.exp(scores-scores.max(-1,keepdims=True))
            a,b,c=(probs/probs.sum(-1,keepdims=True))@np.logaddexp(0,v)
            d=a-b;u=np.maximum(abs(d)-c,0)
            x=x+linear(np.concatenate([np.where(d>=0,u,0),np.where(d<0,u,0),np.maximum(c-abs(d),0)],axis=-1),k+'out')
            f=linear(norm(x,k+'l'),k+'ff.0')
            f=(.5*f*(1+np.vectorize(math.erf)(f/np.sqrt(2)))).astype('f4')
            x=x+linear(f,k+'ff.2')
        return w['emb.weight']@norm(x[-1],'norm')
    def generate(self,prompt,seed=7,steps=48,temperature=.72,top_k=10):
        rng=np.random.default_rng(seed)
        ids=[1,*self.tokenize(prompt),3,2]
        for i in range(steps):
            scores=self.logits(ids)
            top=np.argsort(scores[3:])[-top_k:]+3
            p=np.exp((scores[top]-scores[top].max())/temperature)
            token=int(rng.choice(top,p=p/p.sum()))
            if token==3:break
            ids.append(token);s=self.v[token]
            yield s[2:] if s.startswith('##') else ('' if i==0 or s in '.,!?:;)' else ' ')+s

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('model');cli.add_argument('--prompt');cli.add_argument('--seed',type=int,default=7)
    args=cli.parse_args()
    m=Runtime(args.model)
    if args.prompt is None: print(json.dumps(m.account,indent=2))
    else:
        for part in m.generate(args.prompt,args.seed):print(part,end='',flush=True)
        print()
