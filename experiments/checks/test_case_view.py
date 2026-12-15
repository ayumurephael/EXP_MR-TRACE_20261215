"""Independent historical TimeRCD replay. Test data stay outside official case_assets/scores."""
import sys,base64,gzip,json,pathlib,tempfile
import numpy as np
import case_view as c
root=c.ROOT/'references/cases'
files=json.loads((root/'case-browser.json').read_bytes())['files']
refs={(r['suite'],r['file']):r for r in c._reference()}
assert len(refs)==len(files)==248
total=0
for item in files:
    ref=refs[item['suite'],item['file']]
    assert item['source_sha256']==ref['source_sha256'] and item['events']==ref['events']
    assert item['timercd_vus_pr']==ref['author']['vus_pr']
    raw=(root/'data'/item['id']/'scores.js').read_text(encoding='utf8')
    compressed=json.loads('['+raw.split('(',1)[1].rsplit(')',1)[0]+']')[-1]
    packed=gzip.decompress(base64.b64decode(compressed))
    scores=np.frombuffer(packed,dtype='u1').reshape(8,-1).T.copy().view('<f8').ravel()
    scores=scores[ref['n']:]
    assert len(scores)==ref['n']
    y=np.zeros(len(scores),bool)
    for a,b in ref['events']: y[a:b]=True
    assert c._coverage(y,scores,ref['file'])==ref['author']['coverage'],item['file']
    chart=(c.OUT/ref['asset']).read_text(encoding='utf-8')
    payload=json.loads('['+chart.split('(',1)[1].rsplit(')',1)[0]+']')[-1]
    assert c._digest(scores.tobytes()) == payload['author_score_sha256']
    assert c._trace(y,scores,ref['events'])==payload['author']
    total+=len(scores)
    if item['id']=='c138':
        with tempfile.TemporaryDirectory(dir=c.OUT) as folder:
            path=pathlib.Path(folder)/'test.npz'
            np.savez(path,score=scores,label=y)
            label,data=c._read_score(path,ref,{})
            assert np.array_equal(data,scores) and np.array_equal(label,y)
            path=pathlib.Path(folder)/'test.npy'
            np.save(path,scores)
            label,data=c._read_score(path,ref,{})
            assert np.array_equal(data,scores) and np.array_equal(label,y)
            # Exercise both score encodings without publishing fixture artifacts.
            oldroot, oldref = c.OUT, c._reference
            try:
                c.OUT=pathlib.Path(folder)
                c._reference=lambda:list(refs.values())
                compressed=c.OUT/'ok.npz'
                np.savez_compressed(compressed,score=scores,model='mr',step=17000,
                                    source=ref['source_sha256'],checkpoint='fixture')
                spec={'tsb':{'trace':dict(step=16000,files={ref['file']:dict(path=str(path),vus_pr=item['timercd_vus_pr'],sha256=c._digest(path.read_bytes()))}),
                             'mr':dict(step=17000,checkpoint_sha256='fixture',provisional=True,
                                       files={ref['file']:dict(path=str(compressed),vus_pr=item['timercd_vus_pr'])})}}
                profile=c._manifest(spec)
                assert profile['issues']==0 and c._manifest(spec)==profile
                record=next(q for q in profile['cases'] if q['id']==ref['id'])
                assert record['mr']['coverage']==record['trace']['coverage']==record['author']['coverage']
                assert all((c.OUT/record[key]['asset']).is_file() for key in ['trace','mr'])
                spec['tsb']['mr']['step']=18000
                assert c._manifest(spec)['issues']==1
            finally:
                c.OUT,c._reference=oldroot,oldref
            np.save(path,scores[:-1])
            try:c._read_score(path,ref,{})
            except ValueError:pass
            else:raise AssertionError('Shape error not rejected')
print('Verified 248 TimeRCD files,',total,'points, two protocols, raw hashes, label runs, sampling and diagnostic thresholds.')
