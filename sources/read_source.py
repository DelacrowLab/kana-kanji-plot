import json,zipfile
from kanjivg_source import read_character
from pathlib import Path
w=Path(__file__).parent
here=w.parent/'src'
groups=json.loads((w/'grades.json').read_text('utf8'))
old=json.loads((here/'grade1-source.json').read_text('utf8'));commit=old['commit']
chars=''.join(groups.values());assert len(set(chars))==len(chars)==1026
refs={};boxes={}
with zipfile.ZipFile(w/'kanjivg.zip') as z:
 for c in chars:
    refs[c], boxes[c] = read_character(z, commit, c)
assert old['order']==groups['grade1'] and all(refs[c]==old['characters'][c] for c in old['order'])
(here/'education-source.json').write_text(json.dumps({'commit':commit,'groups':groups,'characters':refs,'components':boxes},ensure_ascii=False,separators=(',',':')),encoding='utf8')
print([(len(g),sum(len(refs[c]) for c in g)) for g in groups.values()])
