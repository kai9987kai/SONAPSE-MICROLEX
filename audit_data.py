"""Independent corpus diagnostics; no use of test targets for model selection."""
from pathlib import Path
import hashlib,json,re
import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
def main():
    names=[];docs=[];groups=[]
    for split in ('fit','dev','test'):
        rows=pq.read_table(f'.cache/data/{split}.parquet',columns=['messages'])['messages'].to_pylist()
        for i,row in enumerate(rows):
            doc=' '.join(m['role']+' '+re.sub(r'\s+',' ',m['content'].lower()).strip() for m in row)
            docs.append(doc);names.append(f'{split}/{i}');groups.append(split)
    matrix=TfidfVectorizer(ngram_range=(3,3),min_df=2,dtype=np.float32).fit_transform(docs)
    hits=[]
    for i in range(0,len(docs),64):
        block=(matrix[i:i+64]@matrix.T).tocoo()
        for a,b,cos in zip(block.row,block.col,block.data):
            a+=i
            if b>a and groups[a]!=groups[b] and cos>=.90:
                hits.append(dict(a=names[a],b=names[b],cosine=float(cos),exact=docs[a]==docs[b]))
    hashes={s:{hashlib.sha256(t.encode()).hexdigest() for t,g in zip(docs,groups) if g==s} for s in set(groups)}
    exact={a+'-'+b:len(hashes[a]&hashes[b]) for a,b in [('fit','dev'),('fit','test'),('dev','test')]}
    Path('reports/data_audit.json').write_text(json.dumps(dict(method='lowercase dialogue word trigram TF-IDF cosine >= .90; min_df=2',exact=exact,candidates=hits),indent=2))
    print(exact,len(hits))
if __name__=='__main__':main()
