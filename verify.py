"""Check published metrics against saved notebook output without executing it."""
import sys,json,re,html
from pathlib import Path
from zipfile import ZipFile
page=Path(__file__).with_name("index.html").read_text()
runs=json.loads(re.search(r"const runs=(.*?);",re.sub(r'(?<=,)\.', '0.',page),re.S)[1])
with ZipFile(sys.argv[1]) as archive:
    nb=json.loads(archive.read(next(n for n in archive.namelist() if n.endswith(".ipynb") and "__MACOSX" not in n)))
text="\n".join("".join(o.get("data",{}).get("text/plain",[])) for c in nb["cells"] for o in c.get("outputs",[]))
for name,*scores in runs:
    key=name.replace("Boosting · ","GB: ").replace("Logistic · ","Logistic: ").replace("Audio","Audio only") if "+" not in name else name.replace("Boosting · ","GB: ").replace("Logistic · ","Logistic: ")
    line=next(s for s in text.splitlines() if s.strip().startswith(key) and "  " in s.strip() and len(s.split())==len(key.split())+4)
    if list(map(float,line.split()[-4:]))!=scores: raise ValueError(line)
    print(name, scores)
print("20 metrics matched.")
