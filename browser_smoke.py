"""Smoke-check offline web assets, real generation, switching and reset."""
from functools import partial
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from threading import Thread
from playwright.sync_api import sync_playwright
from pathlib import Path
import json
def main():
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory='.'))
    Thread(target=server.serve_forever,daemon=True).start()
    with sync_playwright() as p:
        browser=p.chromium.launch()
        page=browser.new_page()
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(f'http://127.0.0.1:{server.server_port}/workbench/')
        page.wait_for_selector('#metrics tr')
        texts={}
        for name in ('rayling-adaptive','rayling-row4'):
            page.select_option('#model',name)
            page.wait_for_function("document.querySelector('#reply').textContent==='Ready' && !document.querySelector('#send').disabled")
            page.click('#send')
            page.wait_for_function("!document.querySelector('#send').disabled")
            texts[name]=page.locator('#reply').inner_text()
            assert texts[name] and texts[name]!='Ready'
            page.click('#clear')
        assert not errors,errors
        Path('reports/browser.json').write_text(json.dumps(dict(greetings=texts,errors=errors,version=browser.version),indent=2))
        browser.close()
    server.shutdown()
if __name__=='__main__':main()
