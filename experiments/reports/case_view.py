"""Offline five-panel case gallery for the two paired TRACE benchmark reports.

Call render({suite: {model: {'step': int, 'files': {csv_name: {'vus_pr': 0..1,
'path': 'local file.npy' or 'local file.npz'}}}}}). Suites tsb/timercd are never
combined. Model keys are mr and trace. Pass each protocol's single global winning
step, never a per-file winner. Include an optional 'provisional': True on a model
whose sweep is still underway. Partial score downloads are safe to display.
The resulting <section> expects case_assets/ next to the parent HTML.
"""
from __future__ import annotations
import gzip
import hashlib
import json
import math
import os
import re
from pathlib import Path
from collections import Counter
import uuid
import numpy as np

ROOT = Path.cwd()
REF = ROOT/'references/failure-analysis'
OUT = ROOT/'case_assets'
COUNTS = {'tsb': 180, 'timercd': 68}
MODELS = ('trace', 'mr')
SCHEMA = 3


def _digest(payload):
    return hashlib.sha256(payload).hexdigest()


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<',r'\u003c')


def _atomic(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    part = path.with_name(path.name + '.' + uuid.uuid4().hex + '.part')
    try:
        part.write_text(data, encoding='utf-8')
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def _coverage(y, score, filename):
    """Match diagnostics/measure.py exactly, including its deterministic tie key."""
    normal = score[~y]
    k = math.floor(.05 * normal.size)
    if not k:
        return [int(y.sum()), 0]
    cut = np.partition(normal, normal.size - k)[normal.size - k]
    need = k - np.count_nonzero(normal > cut)
    # Almost all floats are unique. Ties across labels are the only relevant ones.
    alarm = score > cut
    if np.any(y & (score == cut)):
        seed = int.from_bytes(hashlib.sha256(filename.encode()).digest()[:8],'big')
        tie = np.random.Generator(np.random.PCG64(seed)).permutation(len(y))
        same = tie[(~y) & (score == cut)]
        key = np.partition(same, same.size - need)[same.size - need]
        alarm |= (score == cut) & (tie >= key)
        assert int(np.count_nonzero(alarm[~y])) == k
    return [int(np.count_nonzero(y)), int(np.count_nonzero(alarm & y))]


def _reference():
    """Copy only raw, label and TimeRCD data from the verified reference bundle."""
    index = OUT / 'reference.json'
    if index.is_file():
        bundle = json.loads(index.read_bytes())
        if (bundle['schema'] == SCHEMA and
            all((OUT/x['asset']).is_file() for x in bundle['cases'])):
            return bundle['cases']
    manifest = json.loads((REF/'assets'/'case-manifest.json').read_bytes())['cases']
    diagnoses = json.loads(gzip.decompress((REF/'diagnostics'/'series-diagnostics.json.gz').read_bytes()))
    author_cov = {(x['protocol'],x['file']): x['results']['TimeRCD']['rates_at_5pct']['positive']
                  for x in diagnoses}
    result=[]
    for entry in manifest:
        data = (REF/'assets'/entry['path']).read_bytes()
        if _digest(data) != entry['asset_sha256']:
            raise ValueError('Reference trace hash mismatch: '+entry['file'])
        d = json.loads(data)
        suite, name = entry['suite'],entry['file']
        assert all(d[k] == entry[k] for k in ('suite','file','source_sha256','label_sha256','n','start_row_retained'))
        coverage = author_cov[suite,name]
        assert coverage[0] == d['positive_rows'] == sum(b-a for a,b in d['events'])
        assert d['trace_sampling_buckets']==min(256,d['n'])
        assert d['start_row_retained']==(int(name.split('_tr_')[1].split('_')[0]) if suite=='timercd' else 0)
        uid = suite+'-'+_digest(name.encode())[:12]
        keys = ('suite','file','dataset','n','channels','start_row_retained','events','row_runs','signals','author',
                'source_sha256','source_rows_sha256','label_sha256','author_score_sha256','author_metrics',
                'raw_signal_precision','selection','trace_sampling_buckets','sampling')
        raw = {k:d[k] for k in keys}
        raw['coverage'] = coverage
        asset = 'references/'+uid+'.js'
        _atomic(OUT/asset,'window.traceProfile('+_json(uid)+',"author",'+_json(raw)+');\n')
        info = {k:raw[k] for k in ('suite','file','dataset','n','channels','start_row_retained','source_sha256',
                                   'source_rows_sha256','label_sha256','events')}
        info.update(id=uid,asset=asset,author=dict(vus_pr=d['author_metrics']['VUS-PR'],coverage=coverage))
        result.append(info)
    assert Counter(x['suite'] for x in result)==COUNTS
    assert len(set(x['id'] for x in result))==len(result)
    _atomic(index,_json(dict(schema=SCHEMA,cases=result)))
    return result


def _trace(y, score, intervals):
    # Same exact event neighbours, endpoints and within-bin extrema as the original page.
    n = len(y)
    edges = np.linspace(0,n,min(n,256)+1,dtype=int)
    boundaries = np.asarray(intervals,dtype=np.int64).ravel()
    marks = set(np.clip(np.r_[0,n-1,boundaries,boundaries-1],0,n-1))
    for start, end in zip(edges[:-1],edges[1:]):
        v=score[start:end]
        marks.add(start+v.argmin())
        marks.add(start+v.argmax())
    return [[int(t), float(score[t])] for t in sorted(marks)]


def _read_score(path, ref, record):
    n = ref['n']
    name = ref['file']
    label = np.zeros(n, dtype=bool)
    for a,b in ref['events']:
        label[a:b]=True
    if _digest(label.astype('u1').tobytes()) != ref['label_sha256']:
        raise ValueError('Reference labels: '+name)
    for field in ('source_sha256','label_sha256','source_rows_sha256','start_row_retained','n'):
        if field in record and record[field]!=ref[field]:
            raise ValueError('Inconsistent '+field+' for '+name)
    if path.suffix.lower()=='.npz':
        with np.load(path,allow_pickle=False) as data:
            for field,expected in (('source',ref['source_sha256']), ('model',record.get('model')),
                                   ('step',record.get('step')),('checkpoint',record.get('checkpoint_sha256'))):
                if expected is not None and field in data and str(data[field])!=str(expected):
                    raise ValueError('Mismatched '+field+' in '+name)
            if 'label' in data and not np.array_equal(data['label'], label):
                raise ValueError('Labels disagree: '+name)
            if 'source_rows' in data and _digest(data['source_rows'].astype('<i8').tobytes())!=ref['source_rows_sha256']:
                raise ValueError('CSV rows disagree: '+name)
            score = data['score']
    else:
        score = np.load(path,allow_pickle=False)
    if score.shape != (n,) or not np.all(np.isfinite(score)):
        raise ValueError('Score shape or finiteness: '+name)
    return label, score


def _asset(ref, model, step, record, cache):
    # A new checkpoint or changed source creates a new URL. Old HTML remains readable.
    path = ROOT/record['path']
    stat = path.stat()
    fingerprint = [str(path),stat.st_size,stat.st_mtime_ns,model,step,ref['id'],SCHEMA,
                   record.get('checkpoint_sha256'),record.get('sha256'),record.get('score_array_sha256')]
    key = _digest(_json(fingerprint).encode())
    cached=cache.get(key)
    if not cached or not (OUT/cached['asset']).exists():
        if path.suffix.lower()=='.npy' and record.get('sha256') and _digest(path.read_bytes())!=record['sha256']:
            raise ValueError('Score file hash mismatch: '+ref['file'])
        y, score = _read_score(path,ref,dict(record,model=model,step=step))
        if record.get('score_array_sha256') and _digest(score.tobytes())!=record['score_array_sha256']:
            raise ValueError('Score array hash mismatch: '+ref['file'])
        digest = _digest(np.ascontiguousarray(score,dtype='<f8').tobytes())
        asset = f"scores/{ref['id']}-{model}-{step}-{digest[:16]}.js"
        points = _trace(y,score,ref['events'])
        coverage = _coverage(y,score,ref['file'])
        payload = dict(score=points,step=step,score_float64_sha256=digest,coverage=coverage)
        _atomic(OUT/asset,'window.traceProfile('+_json(ref['id'])+','+_json(model)+','+_json(payload)+');\n')
        cached=cache[key]=dict(asset=asset,coverage=coverage)
    return cached


def _manifest(best):
    rows=[]
    flags={}
    issues=[]
    refs=_reference()
    cache_path=OUT/'score-cache.json'
    cache=json.loads(cache_path.read_bytes()) if cache_path.exists() else {}
    prev=len(cache)
    for suite,models in best.items():
        if suite not in COUNTS:
            raise ValueError('Unknown suite: '+suite)
        for model in MODELS:
            if not models.get(model): continue
            cfg=models[model]
            step=int(cfg['step'])
            if step not in range(16000,24001,1000): raise ValueError('Unexpected step '+str(step))
            flags[suite+'-'+model]=dict(step=step,provisional=bool(cfg.get('provisional')))
            foreign=set(cfg['files'])-{r['file'] for r in refs if r['suite']==suite}
            if foreign: raise ValueError('Unexpected filenames '+str(sorted(foreign)[:2]))
    for ref in refs:
        row = {k:ref[k] for k in ('id','file','dataset','n','channels','suite','start_row_retained')}
        row.update(events=len(ref['events']),author={**ref['author'],'asset':ref['asset']})
        for model in MODELS:
            cfg=best.get(ref['suite'],{}).get(model)
            if not cfg: continue
            record=cfg['files'].get(ref['file'])
            if not record: continue
            try:
                value=float(record['vus_pr'])
                if not 0<=value<=1: raise ValueError('VUS-PR outside [0,1]')
                step=int(cfg['step'])
                row[model]=dict(step=step,vus_pr=value)
                if record.get('path'):
                    path = Path(record['path'])
                    if not path.is_absolute():
                        if path.parts and path.parts[0]=='scores':
                            path = ROOT/ref['suite']/model/str(step)/path
                        else:
                            path = ROOT/path
                    if path.is_file():
                        normalized=dict(record,path=str(path))
                        if 'checkpoint_sha256' in cfg:
                            normalized['checkpoint_sha256']=cfg['checkpoint_sha256']
                        row[model].update(_asset(ref,model,step,normalized,cache))
            except (OSError,ValueError,KeyError,TypeError,EOFError) as exc:
                row.pop(model,None)
                issues.append([ref['suite'],ref['file'],model,str(exc)])
        rows.append(row)
    if prev!=len(cache):
        _atomic(cache_path,_json(cache))
    if issues or (OUT/'errors.json').exists():
        _atomic(OUT/'errors.json',_json(issues))
    return dict(cases=rows,near=1,checkpoints=flags,issues=len(issues))


def render(best=None):
    """Insert in HTML body. The report lives beside the case_assets directory."""
    cfg=_manifest(best or {})
    def read(file):return (Path(__file__).with_name("templates")/file).read_text(encoding='utf8')
    return ('<style>'+read('explorer.css')+'</style>\n'+read('template.html')+
            '\n<script id="trace-cases-data" type="application/json">'+_json(cfg)+'</script>\n'+
            '<script>'+read('explorer.js')+'</script>\n')


if __name__=='__main__':
    import sys
    page = render(json.loads(Path(sys.argv[1]).read_bytes()) if len(sys.argv)>1 else {})
    print('Embedded gallery characters:',len(page))
