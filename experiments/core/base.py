from pathlib import Path
import hashlib, tempfile, os, json
import numpy as np
HERE=Path(os.environ.get("MRTRACE_ROOT", Path.cwd())).resolve()
DATA=Path(os.environ.get("MRTRACE_DATA", HERE/"benchmarks")).resolve()
MR='47e9113f2542b8f3daed7d3c48f0efb257df9d87'
TR='aaf1f755388514304378f97e0ef1f16b42a48daf'
ARCH={'mr':'mr-trace-w256-atf-stats-v1','trace':'srsa-acer-gru-w256-v1'}
def ck(m,s):
    root=Path(os.environ.get("MRTRACE_CHECKPOINTS", HERE/"checkpoints")).resolve()
    return root/m/f'step-{s:06d}.pt'
def script(p):
    """Resolve old flat script paths for fingerprints and report hyperlinks."""
    p=Path(p)
    if p.suffix=='.py' and p.resolve().parent==HERE:
        hits=list(Path(__file__).resolve().parents[1].glob('*/'+p.name))
        if len(hits)>1:
            raise RuntimeError(f'Ambiguous module {p.name}: {hits}')
        if hits:
            return hits[0]
    return p
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    h=hashlib.sha256()
    with open(script(p),'rb') as f:
        while buf:=f.read(4<<20):h.update(buf)
    return h.hexdigest()
def emit(p,val):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        if p.suffix=='.npz':np.savez_compressed(f,**val)
        elif p.suffix=='.npy':np.save(f,val,allow_pickle=False)
        else:f.write(json.dumps(val,ensure_ascii=False,allow_nan=False).encode())
    os.replace(f.name,p)
def taskdir(m,s,split='eva'):
    return HERE/('tsb' if split=='eva' else 'tuning')/m/str(s)
def order():
    return [(m,s*1000) for m in ('mr','trace') for s in range(16,25)]
def observations(row):
    import pandas as pd
    p=DATA/'TSB-AD-M'/row['file']
    if sha(p)!=row['source_sha']:raise ValueError(p)
    frame=pd.read_csv(p,usecols=lambda c:c!='Label').dropna()
    x=frame.to_numpy(dtype='float32')
    if x.shape!=(row['n'],row['channels']) or not np.isfinite(x).all():raise ValueError((p,x.shape))
    return x
