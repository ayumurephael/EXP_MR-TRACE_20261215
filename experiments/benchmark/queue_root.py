from base import *
import time,sys,subprocess,traceback
from work import claim
def run():
    from rca_protocol import PANELS
    while True:
        pending=0
        for suite in ('core','slrca','sparce','aerca'):
            for m,s in order():
                p=HERE/f'rca/{m}/{s}/summary.json'
                def done():
                    return p.exists() and {r['panel'] for r in read(p)['rows'] if r['suite'].lower()==suite}=={k for j,k in PANELS if j.lower()==suite}
                if done():continue
                pending+=1
                if not ck(m,s).exists() or (suite=='aerca' and not Path(__file__).with_name('rca_endpoints.py').exists()):continue
                with claim(p.parent/'busy') as yes:
                    if yes and not done():
                        print('begin',m,s,suite,flush=True)
                        rc=subprocess.run([sys.executable,'-m','rca_run','--model',m,'--step',str(s),'--checkpoint',str(ck(m,s)),'--suite',suite]).returncode
                        if rc:print('FAILED',m,s,suite,rc);time.sleep(15)
        if not pending:return
        time.sleep(30)
if __name__=='__main__':run()
