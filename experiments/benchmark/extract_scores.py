"""Portable case payload. Only lossless score arrays from the exact requested receipt."""
import sys,json,io,tarfile,pathlib,numpy as np,hashlib
base=pathlib.Path(sys.argv[1])
d=json.loads((base/'summary.json').read_bytes())
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as t:
    for i in sys.argv[2:]:
        key=sorted(d['files'])[int(i)]
        r=d['files'][key]
        name=pathlib.Path(key).stem+'.npy'
        path=base/r['path']
        if path.suffix=='.npz':
            with np.load(path,allow_pickle=False) as a:
                assert str(a['checkpoint'])==d['checkpoint_sha256']
                buf=io.BytesIO()
                np.save(buf,a['score'],allow_pickle=False)
                b=buf.getvalue()
        else:b=path.read_bytes()
        item=tarfile.TarInfo(name);item.size=len(b);t.addfile(item,io.BytesIO(b))
