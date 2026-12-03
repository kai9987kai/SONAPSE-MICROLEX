from campaign import *
from runtime import Runtime
import hashlib
def main():
    data=r.load('.cache/data/dev.parquet'); rows=[]
    for path in [Path('exports/rayling-row4.microlex'),Path('exports/rayling-adaptive.microlex')]:
        runtime=Runtime(path); model=r.Model(len(runtime.v)).eval()
        model.load_state_dict({k:torch.tensor(v) for k,v in runtime.w.items()})
        lex=Parts(runtime.v)
        ids=[1,*lex.ids('What should I draw today?'),3,2]
        with torch.inference_mode():
            expected=model(torch.tensor([ids]))[0,-1].numpy()
            parity=float(abs(expected-runtime.logits(ids)).max())
            assert parity<.001
            loss=[]
            for dialogue in data:
                x,y=r.encode([dialogue],lex)
                logits=model(x)
                loss.append([float(F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='sum'))/math.log(2),int((y!=-100).sum())])
        rows.append(dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),max_logit_difference=parity,dialogue_loss_count=loss))
    a,b=[np.array(row['dialogue_loss_count']) for row in rows]
    ix=np.random.default_rng(2026).integers(len(a),size=(10000,len(a)))
    delta=((b[:,0]-a[:,0])[ix].sum(1)/a[:,1][ix].sum(1))
    Path('reports/paired.json').write_text(json.dumps(dict(models=rows,bootstrap_CI95=np.quantile(delta,[.025,.975]).tolist()),indent=2))
if __name__=='__main__':main()
