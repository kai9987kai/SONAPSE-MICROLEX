import unittest,zlib,struct,json,hashlib
from pathlib import Path
import numpy as np
from microlex import section,encode,decode,load,MAGIC
from runtime import Runtime

class PackageTests(unittest.TestCase):
    def test_signed_odd_and_group_tail(self):
        a=np.array([[-1,0,1],[0,.1,.2],[0,0,0]],dtype='f4')
        for bits in (4,8):
            for group in (1,2,3):
                blob=encode({},dict(w=section(a,bits,group)))
                _,w,c=decode(blob)
                np.testing.assert_allclose(w['w'],a,atol=.075)
                self.assertEqual(c['total'],c['compressed_payload']+c['header'])
    def test_corrupt_files(self):
        b=encode({},dict(w=section(np.ones(3))))
        for data in (b[:-1],b+b'!',b[1:]):
            with self.assertRaises(ValueError):decode(data)
    def test_malformed_dimensions(self):
        s=json.dumps(dict(tensors=dict(w=[[2**60,2],4,1]))).encode()
        p=zlib.compress(struct.pack('<I',len(s))+s)
        with self.assertRaises(ValueError):decode(MAGIC+hashlib.sha256(p).digest()+p)
    def test_exports(self):
        for p in Path('exports').glob('*.microlex'):
            m=Runtime(p)
            self.assertTrue(np.isfinite(m.logits([1,2])).all())
            self.assertEqual(p.stat().st_size,m.account['total'])
    def test_torch_gru_parity(self):
        import torch
        from torch import nn
        p=Path('exports/gru-23-row4.microlex')
        m=Runtime(p);h=m.meta['width'];gru=nn.GRU(h,h,batch_first=True)
        gru.load_state_dict({k[4:]:torch.tensor(v) for k,v in m.w.items() if k.startswith('gru.')})
        ids=[1,20,311,3,2];e=torch.tensor(m.w['embedding.weight'])
        out,_=gru(e[ids][None])
        np.testing.assert_allclose((out[0,-1]@e.T).detach().numpy(),m.logits(ids),atol=.00003)

if __name__=='__main__':unittest.main()
