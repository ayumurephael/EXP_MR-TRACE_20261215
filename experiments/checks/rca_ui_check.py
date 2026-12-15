"""Exercise the 41-panel picker with archive fixtures only in memory."""
import re
import subprocess
import json
import rca_report as rr
from pathlib import Path

def check():
    base=Path.cwd()
    hist=base/'references/rca/report.json'
    data=json.loads(hist.read_bytes())
    r=[v for v in data['rows'] if v['step']==16000]
    original=rr.records
    try:
        rr.records=lambda _: [dict(model='mr',step=16000,selection_mrr=rr.select(r),rows=r)]
        html=rr.render(base)
    finally:
        rr.records=original
    d=re.search('id="trca-data">(.*?)</script>',html).group(1)
    js=rr.JS.split('<script>')[1].split('</script>')[0]
    pre='const elems={};const document={getElementById:k=>elems[k]??={value:0,setAttribute(){}}}; document.getElementById("trca-data").textContent='+json.dumps(d)+';'
    post="""
    for(let n=0;n<41;n++){
      let t=elems["trca-table"].innerHTML;
      if(t.split("<tr").length!==20||!t.includes("title="))throw Error(n);
      if(n<40)elems["trca-next"].onclick();
    }
    console.log("OK 41 panels, 18 rows each")
    """
    subprocess.run(['node'],input=pre+js+post,encoding='utf8',check=True)

if __name__=="__main__":
    check()
