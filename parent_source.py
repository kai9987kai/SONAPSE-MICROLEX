from fetch_rayling import api,fetch,base
import requests
from pathlib import Path
parent=base.rsplit('/',1)[0]
entries=requests.get(api+'tree',params=dict(ref='59ddb22',path=parent,per_page=100)).json()
for e in entries:
    if e['name'] in ('rayling.py','README.md','pack.py'):
        fetch(e)
print("Retrieved parent evaluator sources")
