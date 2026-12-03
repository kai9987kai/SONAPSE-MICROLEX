"""Budget-matched allocation controls selected by file size alone, scored on development."""
import itertools
from campaign import Path,json,parts,read,Parts,r,score
from microlex import encode,decode,load,section
def main():
    target=Path('exports/rayling-adaptive.microlex')
    cfg=load(target)[0];cfg.pop('tensors')
    initial=json.loads((parts/'row4/model.json').read_text())['weights']
    raw=(parts/'row4/weights.bin').read_bytes()
    baseline={k:([sh,4 if t=='q4' else 32,1 if t=='q4' else 0],raw[o:o+s])
              for k,(sh,t,o,s,n) in initial.items()}
    assert encode(cfg,baseline)==Path('exports/rayling-row4.microlex').read_bytes()
    vocab,w=read(parts)
    upgrades={k:section(v,8,1) for k,v in w.items() if v.ndim==2 and k!='emb.weight'}
    budget=target.stat().st_size
    def build(keys):
        return encode(cfg,dict(baseline,**{k:upgrades[k] for k in keys}))
    candidates=[]
    for length in range(1,len(upgrades)+1):
        for keys in itertools.combinations(upgrades,length):
            blob=build(keys)
            if len(blob)<=budget and blob!=target.read_bytes():
                candidates.append((len(blob),keys))
    model=r.Model(len(vocab)).eval()
    dev=r.encode(r.load('.cache/data/dev.parquet'),Parts(vocab))
    controls=[]
    for size,keys in sorted(candidates,reverse=True)[:5]:
        metrics=score(model,decode(build(keys))[1],dev)
        controls.append(dict(bytes=size,int8_matrices=keys,validation=metrics))
    Path('reports/allocation_controls.json').write_text(json.dumps(dict(budget=budget,eligible=len(candidates),
                  selection='five nearest alternative allocations at or below frozen export size; no loss used in selection',controls=controls),indent=2))
if __name__=='__main__':main()
