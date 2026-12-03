"""Compare ablation, magnitude and random structured pruning at equal width."""
from train import GRU
from campaign import Path,Parts,r,np,torch,json,score
from microlex import load,encode,section


def compact(w,ids):
    h=w['embedding.weight'].shape[1]
    rows=np.concatenate([ids+i*h for i in range(3)])
    out={'embedding.weight':w['embedding.weight'][:,ids]}
    for gate in ('ih','hh'):
        out[f'gru.weight_{gate}_l0']=w[f'gru.weight_{gate}_l0'][np.ix_(rows,ids)]
        out[f'gru.bias_{gate}_l0']=w[f'gru.bias_{gate}_l0'][rows]
    return out

def masked(w,drop):
    result={k:v.copy() for k,v in w.items()}
    result['embedding.weight'][:,drop]=0
    for key in ('gru.weight_ih_l0','gru.weight_hh_l0'):result[key][:,drop]=0
    return result

def main():
    cfg,w,_=load('exports/gru-23-row4.microlex')
    cfg.pop('tensors');vocab=cfg['vocab'];h=cfg['width']
    lex=Parts(vocab);model=GRU(len(vocab),h).eval()
    cal=r.encode(r.load('.cache/data/fit.parquet')[:12],lex)
    dev=r.encode(r.load('.cache/data/dev.parquet'),lex)
    penalties=[score(model,masked(w,[i]),cal)['bits_per_target'] for i in range(h)]
    ranks={'causal':np.argsort(penalties),'magnitude':np.argsort(np.linalg.norm(w['embedding.weight'],axis=0)),
           'random':np.random.default_rng(408).permutation(h)}
    result={}
    for name,rank in ranks.items():
        drop=rank[:8];keep=np.setdiff1d(np.arange(h),drop);small=compact(w,keep)
        reduced=GRU(len(vocab),len(keep))
        model.load_state_dict({k:torch.tensor(v) for k,v in masked(w,drop).items()})
        reduced.load_state_dict({k:torch.tensor(v) for k,v in small.items()})
        with torch.inference_mode():
            x=cal[0][:2];err=float((model(x)-reduced(x)).abs().max())
            assert err<.0001
        path=Path('exports')/f'pruned-{name}.microlex'
        path.write_bytes(encode(dict(cfg,width=len(keep)),{k:section(v) for k,v in small.items()}))
        result[name]=dict(removed=drop.tolist(),max_logit_difference_before_requantization=err,bytes=path.stat().st_size,
                          validation=score(reduced,load(path)[1],dev))
    Path('reports/pruning.json').write_text(json.dumps(dict(protocol='M07/M08',source='gru-23-row4',calibration_dialogues=12,results=result),indent=2))
if __name__=='__main__':main()
