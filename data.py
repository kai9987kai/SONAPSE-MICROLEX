from pathlib import Path
import random,hashlib,json,requests
import pyarrow.parquet as pq
revision='14f543216b9ba42b6b951dc5bd199460d193b162'
if __name__=='__main__':
    cache=Path('.cache/data')
    cache.mkdir(parents=True,exist_ok=True)
    receipt={}
    for split in ('train','test'):
        url=f'https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k/resolve/{revision}/data/{split}_sft-00000-of-00001.parquet'
        r=requests.get(url,timeout=60)
        r.raise_for_status()
        dest=cache/(split+'.parquet')
        dest.write_bytes(r.content)
        receipt[split]=dict(url=url,sha256=hashlib.sha256(r.content).hexdigest(),bytes=len(r.content))
    t=pq.read_table(cache/'train.parquet')
    idx=list(range(len(t)))
    random.Random(252).shuffle(idx)
    for name,ids in [('dev',idx[:160]),('fit',idx[160:])]:
        pq.write_table(t.take(sorted(ids)),cache/(name+'.parquet'))
    receipt.update(dev_indices=sorted(idx[:160]),license='Apache-2.0 per dataset card',test_policy='Reserved; excluded from pilot evaluation')
    Path('evidence/dataset.json').write_text(json.dumps(receipt,indent=2))
