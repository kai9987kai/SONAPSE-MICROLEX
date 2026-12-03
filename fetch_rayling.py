from pathlib import Path
from urllib.parse import quote
import requests, hashlib, json, concurrent.futures
api='https://gitlab.com/api/v4/projects/ai-village-agents%2Fopen-chat%2Fmoon-line/repository/'
base='public/pleccative/rayling/wordparts'
def fetch(entry):
    name=entry['path']
    r=requests.get(api+'blobs/'+entry['id']+'/raw',timeout=45)
    r.raise_for_status()
    content=r.content
    assert hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()==entry['id']
    dest=Path('.cache')/name
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_bytes(content)
    return dict(path=name,blob=entry['id'],bytes=len(content),sha256=hashlib.sha256(content).hexdigest())
if __name__=='__main__':
    entries=requests.get(api+'tree',params=dict(ref='59ddb22',path=base,recursive='true',per_page=100),timeout=30).json()
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        records=list(pool.map(fetch,[e for e in entries if e['type']=='blob']))
    Path('evidence/rayling.json').write_text(json.dumps(records,indent=2))
