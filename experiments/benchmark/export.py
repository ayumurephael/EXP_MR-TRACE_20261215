from base import *
from shifted_attention.evaluation.inference import export_checkpoint
import torch,time
while True:
    left=0
    for m,s in order():
        src=ck(m,s);dest=HERE/'weights'/f'{m}{s}.pt'
        if dest.with_suffix('.json').exists():continue
        left+=1
        if not src.exists():continue
        state=torch.load(str(src),map_location="meta",weights_only=False,mmap=True)
        assert state['model_config']['architecture_id']==ARCH[m] and state['step']==s and state['cursor']==24*s
        export_checkpoint(src,dest,'tsad')
        data=torch.load(str(dest),map_location='cpu',weights_only=True)
        emit(dest.with_suffix('.json'),dict(model=m,step=s,checkpoint=data['checkpoint_sha256'],weights=sha(dest)))
        print('exported',m,s,src,flush=True)
    if not left:break
    time.sleep(90)
