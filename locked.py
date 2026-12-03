"""Execute the frozen MICROLEX test protocol."""
from campaign import Path,r,Parts,read,parts,np,torch,F,math,json
from microlex import load
import hashlib
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    cache=Path('.cache/data')
    receipt=json.loads(Path('evidence/dataset.json').read_text())
    assert digest(cache/'test.parquet')==receipt['test']['sha256']
    dev=json.loads(Path('reports/paired.json').read_text())
    src=json.loads(Path('evidence/rayling.json').read_text())
    for name in ('model.json','weights.bin'):
        assert digest(parts/name)==next(e['sha256'] for e in src if e['path'].endswith('/wordparts/'+name))
    vocab,original=read(parts)
    models={'int8':original}
    for row in dev['models']:
        path=Path('exports')/row['file']
        assert digest(path)==row['sha256']
        models[path.stem]=load(path)[1]
    lex=Parts(vocab)
    rows=[r.encode([d],lex) for d in r.load(cache/'test.parquet')]
    counts=np.array([int((y!=-100).sum()) for _,y in rows])
    report={}; losses={}
    model=r.Model(len(vocab)).eval()
    with torch.inference_mode():
        for name,w in models.items():
            model.load_state_dict({k:torch.tensor(v) for k,v in w.items()})
            values=np.array([float(F.cross_entropy(model(x).flatten(0,1),y.flatten(),reduction='sum'))/math.log(2) for x,y in rows])
            losses[name]=values
            report[name]=dict(bits_per_target=values.sum()/counts.sum(),dialogue_bits=values.tolist())
    delta=losses['rayling-adaptive']-losses['rayling-row4']
    ix=np.random.default_rng(2026).integers(len(rows),size=(10000,len(rows)))
    receipt=dict(protocol_commit='362ccf9',targets=int(counts.sum()),dialogue_counts=counts.tolist(),results=report,
        difference=float(delta.sum()/counts.sum()),CI95=np.quantile(delta[ix].sum(1)/counts[ix].sum(1),[.025,.975]).tolist())
    Path('reports/test.json').write_text(json.dumps(receipt,indent=2))
    print({k:v['bits_per_target'] for k,v in report.items()},receipt['CI95'])
if __name__=='__main__':main()
