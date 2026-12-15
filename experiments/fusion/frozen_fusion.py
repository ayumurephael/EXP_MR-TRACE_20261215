"""MR-TRACE 22k offline readout. No labels, names, thresholds or reference prefix.
Run detect(reader, x) on a float32 [T,C] matrix accepted by detector.Reader.
Both fixed variants use the same twelve whole-grid forwards. Call combine()
when the six aligned raw logits and mean increment score are already available.
"""
import numpy as np
from fusion_balance import estimators,blends

def combine(raw_logits,increment_mean):
    z=np.asarray(raw_logits,dtype=np.float64)
    h=np.asarray(increment_mean,dtype=np.float64)
    if z.shape!=(6,h.size) or h.ndim!=1 or not len(h) or not np.isfinite(z).all() or not np.isfinite(h).all() or np.any(h<0):
        raise ValueError('expected 6 by T finite logits and T finite nonnegative increment scores')
    levels=estimators(z)
    return {'ptrim/level8':blends(levels['ptrim'],h)['level8'],
            'trim/contrast4':blends(levels['trim'],h)['contrast4']}

def detect(reader,x):
    import torch
    from detector import channels
    from neural50 import signal
    x=np.ascontiguousarray(x,dtype='float32')
    if x.ndim!=2 or 0 in x.shape or not np.isfinite(x).all():
        raise ValueError('expected a finite, nonempty [time,channels] matrix')
    with torch.inference_mode():
        z=np.stack(list(channels(len(x),reader.infer(x))))
        h=signal(reader,x,'increment')
    return combine(z,h)
if __name__=='__main__':
    # CPU path: byte-exact reproduction of the separately scored series.
    import a100
    from base import read,HERE,hashlib
    from fusion_check import _raw,_delta
    d=HERE/'fusion51'
    expected=read(d/'balance-verified.json')
    assert expected['ok']
    rows={r['file']:r for r in read('tsb/mr/22000/summary.json')['series']}
    matches=0
    for r in expected['rows']:
        rec=rows[r['file']]
        pred=combine(_raw(rec),_delta(rec,'mean'))
        for k,v in pred.items():
            assert hashlib.sha256(v.tobytes()).hexdigest()==r['values'][k]['sha'],(rec['file'],k)
            matches+=1
    assert matches==360
    print('Verified',matches,'full-length output hashes')
