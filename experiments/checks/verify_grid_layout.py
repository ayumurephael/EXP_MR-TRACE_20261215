"""Offline schema integration test. Mock missing cohorts in memory. Never write any scores or reports."""
import copy
from unittest.mock import patch
import fusion_summary as g
from base import *
import page50,fusion_show as h
D=HERE/'fusion51'
real=g.load
template={s:read(next((D/'scores'/s/'eva').glob('016*.json'))) for s in ('raw','twin','order','joint','cross','extra')}
def mock(stage,sp,names):
    if stage in ('outer','pair','balance'):return real(stage,sp,names)
    refs=real('outer',sp,names)
    other=real('pair',sp,names)if stage in ('joint','order')else {}
    more=real('balance',sp,names)if stage=='cross'else {}
    out={}
    for fn,src in names.items():
        a=template[stage];data=copy.deepcopy(a['data'])
        if stage=='raw':
            for k in ('raw','mix'):
                data[k]['mean']=refs[fn]['data'][k]['mean']
        if stage=='order':
            for key in g.O:data['mix4']['mean'][key]=other[fn]['data']['pair'][key]['l4']
        if stage=='joint':
            for key in g.O:data['joint'][key+'/mean']=other[fn]['data']['pair'][key]
        if stage=='cross':
            for i in data['cross']['mean']:
                aa,bb=i.split('/')
                data['cross']['mean'][i]=more[fn]['data']['balance'][aa][bb]
        out[fn]=dict(**{**a,'data':data,'file':fn,'source':src,'counts':refs[fn]['counts']})
    return out
def test():
    if (D/'joint-verified.json').exists():
        print('All joint data verified. Use the real report via check51.mjs.');return
    with patch.object(g,'load',mock),patch.object(g,'emit',lambda *args:None):
        a=g.summary()
        assert a['total']==a['finished']==6312
        for mode in a['modes']:assert len(a['blocks'][mode]['grid'])==14
        with patch.object(h,'summary',lambda:a):
            text=h.render(page50.table)
            assert text.count('class="fg-scroll"')==4 and 'robust-inner'in text
            assert '6,312 / 6,312'in text and '6,312 / 6,312'in text
        print('OK: complete layout for all 9 receipts, 4 heatmaps, 6312 cells. Mocked scores in memory only.')
if __name__=='__main__':test()
