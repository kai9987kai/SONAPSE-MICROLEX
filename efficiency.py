"""Measure standalone NumPy inference in a fresh interpreter for each package."""
import hashlib,json,os,platform,subprocess,sys,time
from pathlib import Path
def measure(path):
    import psutil
    start=time.perf_counter()
    from runtime import Runtime
    import numpy as np
    m=Runtime(path)
    load_time=time.perf_counter()-start
    ids=[1,*m.tokenize('Hello!'),3,2]
    m.logits(ids)
    start=time.perf_counter()
    for _ in range(16):m.logits(ids)
    wall=time.perf_counter()-start
    rss=psutil.Process().memory_info()
    print(json.dumps(dict(file=path.name,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        load_seconds_including_numpy_import=load_time,mean_logits_ms=wall*1000/16,context_tokens=len(ids),
        windows_peak_working_set_bytes=getattr(rss,'peak_wset',None),rss_bytes=rss.rss,
        parameter_count=sum(w.size for w in m.w.values()),expanded_weight_bytes=sum(w.nbytes for w in m.w.values()))))
if __name__=='__main__':
    if len(sys.argv)>1:measure(Path(sys.argv[1]))
    else:
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        results=[json.loads(subprocess.check_output([sys.executable,__file__,str(p)],env=env,text=True))
                 for p in sorted(Path('exports').glob('*.microlex'))]
        import numpy
        folder=Path(numpy.__file__).parent
        record=dict(python=sys.version,platform=platform.platform(),cpu=platform.processor(),numpy=numpy.__version__,
            numpy_package_tree_bytes=sum(p.stat().st_size for p in folder.rglob('*') if p.is_file()),
            python_executable_bytes=Path(sys.executable).stat().st_size,
            reference_runtime_source_bytes=sum(Path(f).stat().st_size for f in ['runtime.py','microlex.py']),
            note='NumPy package tree excludes separately installed libraries. Python executable excludes shared runtime DLL and standard library. Peak working set includes psutil and interpreter.',
            results=results)
        Path('reports/efficiency.json').write_text(json.dumps(record,indent=2))
