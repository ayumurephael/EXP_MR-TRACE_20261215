from base import *
import sys,time,subprocess
from work import claim
if __name__=='__main__':
    predict=sys.argv[1]=='predict'
    while True:
        left=0
        for m,s in order():
            d=HERE/'timercd'/m/str(s)
            if (d/('predicted.json' if predict else 'summary.json')).exists():continue
            left+=1
            if not ck(m,s).exists() or (not predict and not (d/'predicted.json').exists()):continue
            with claim(d/('predict.lock' if predict else 'grade.lock')) as ok:
                if not ok:continue
                print('paper',m,s,'predict' if predict else 'score',flush=True)
                rc=subprocess.run([sys.executable,'-m','paper_eval','--checkpoint',str(ck(m,s)),'--output',str(d),'--predict-only' if predict else '--score-only']).returncode
                if rc: print('FAILED',m,s,rc);time.sleep(25)
        if not left:break
        time.sleep(20)
