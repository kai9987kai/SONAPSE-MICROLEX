from pathlib import Path
import requests, json, concurrent.futures, subprocess
github=requests.Session()
github.headers['Authorization']='Bearer '+subprocess.check_output(['gh','auth','token'],text=True).strip()
from urllib.parse import quote
root=Path('evidence')
root.mkdir(exist_ok=True)
def inventory(name):
    url='https://api.github.com/repos/kai9987kai/'+name
    r=github.get(url,timeout=20)
    row=dict(name=name,url=url,status=r.status_code)
    if r.ok:
        info=r.json()
        commit=github.get(url+'/commits/'+info['default_branch'],timeout=20).json()['sha']
        tree=github.get(url+'/git/trees/'+commit,timeout=20).json()['tree']
        row.update(commit=commit,license=info.get('license'),entries=[e['path'] for e in tree])
        readme=requests.get('https://raw.githubusercontent.com/kai9987kai/'+name+'/'+commit+'/README.md',timeout=20)
        row['readme_excerpt']=readme.text[:700] if readme.ok else None
    return row
names='SONAPSE-central SUPERMIX-central SONAPSE-PICO SONAPSE-PICO2 SONAPSE-PLATONIC SONAPSE-SUPERMIX-PROMETHEAN SONAPSE-NEXUS SONAPSE-RECURSION SONAPSE-MORPHOGENESIS SONAPSE-CONNECTOME Supermix-Tether Supermix-Archimedes Supermix-Poseidon supermix-dataproject'.split()
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(inventory,names))
    (root/'inventory.json').write_text(json.dumps(rows,indent=2))
    url='https://gitlab.com/api/v4/projects/'+quote('ai-village-agents/open-chat/moon-line',safe='')+'/repository/tree'
    r=requests.get(url,params=dict(ref='59ddb22',path='public/pleccative/rayling/wordparts',per_page=100),timeout=30)
    print(r.status_code,r.text[:5000])

