"""Make ordered, line-addressable reading windows. Line ranges pin these editions."""
from pathlib import Path
import hashlib,zipfile,re,json,sys,urllib.request
sources=[
('quran','Qur’an • J. M. Rodwell',2800,[(1031,26629)]),
('gita','Bhagavad Gita • Edwin Arnold',2388,[(172,3235)]),
('upanishads','Upanishads with commentary • Paramananda',3283,[(289,2651)]),
('dhp','Dhammapada • F. Max Müller',2017,[(93,1721)]),
('tao','Tao Te Ching • James Legge',216,[(56,1489)]),
('analects','Analects • James Legge',3330,[(66,3212)]),
('vedas','Vedic hymns • selections in E. Wilson, ed.',12894,[(259,1842)]),
('avesta','Zend-Avesta • selections in E. Wilson, ed.',12894,[(2393,4283)]),
('buddha','Life of Buddha • Samuel Beal',12894,[(11097,17123)]),
('hebraic','Hebraic Literature • selections and notes, M. Harris, ed.',14368,[(293,17265)]),
('mormon','Book of Mormon • Joseph Smith',17,[(164,31217)]),
('ramayana','Ramayana • R. T. H. Griffith',24869,[(660,58156)]),
('maha','Mahabharata I • K. M. Ganguli',15474,[(254,22147),(22184,29220),(29257,58032)]),
('maha','Mahabharata II • K. M. Ganguli',15475,[(63,5688),(5962,22928),(23128,36538),(38455,60543)]),
('maha','Mahabharata III • K. M. Ganguli',15476,[(69,65377)]),
('maha','Mahabharata IV • K. M. Ganguli',15477,[(72,24282),(27121,34661),(35732,38520),(38824,40811)]),
('egypt','Egyptian Book of the Dead • P. Le Page Renouf and É. Naville',69566,[(930,20214)]),
('popol','Popol Vuh • retelling by Lewis Spence',56550,[(204,621)]),
('table','Table-Talk of Mohammad • Stanley Lane-Poole selection',58426,[(4192,5149)]),
('rumi','Rumi • selections compiled by F. Hadland Davis',45159,[(920,2500)]),
('enoch','1 Enoch • R. H. Charles',77935,[(954,5316)]),
('confessions','Confessions • Augustine',3296,[(51,9367)]),
('imitation','Imitation of Christ • William Benham',1653,[(223,6912)]),
('carus','Gospel of Buddha • compilation by Paul Carus',35895,[(527,9638)])]
def windows(key,edition,lines):
 buf=[]
 for ref,line in lines:
  line=re.sub(r'\[(?:FN#)?\d+\]|\(\d+\)|\d+(?::\d+)?|[_*=]','',line)
  for word in re.findall(r"[^\W\d_]+(?:[’'][^\W\d_]+)*",line):
   buf.append((ref,word))
   if len(buf)==64:
    yield [key,str(edition),buf[0][0],ref,' '.join(w for _,w in buf[:32]),' '.join(w for _,w in buf[32:])]
    buf=[]
def section(key,ls,a,b):
 take=True
 for n in range(a,b+1):
  s=ls[n-1].strip()
  if key=='quran':
   if s.startswith('SURA'):take=True;continue
   if s.startswith('____'):take=False
   if re.match(r'^(MECCA|MEDINA|MECCA AND MEDINA|In the Name of God, the Compassionate)',s,re.I):continue
  if key=='egypt':
   if re.match(r'^CHAPTER [IVXLC]+\.',s):take=True;continue
   if s=='NOTES.':take=False
  if re.match(r'^(?:CHAPTER|SECTION|BOOK|CHAP\.|Canto) [IVXLC]+\b',s):s=re.sub(r'^[\w.]+ [IVXLC]+\b','',s)
  if take and s:yield n,s
def make():
 raw=Path('raw');raw.mkdir(exist_ok=True)
 info=[];rows=[]
 bible=Path('../bible/bible.zip')
 if not bible.exists():bible=raw/'bible.zip'
 def read(file,url):
  if not file.exists():urllib.request.urlretrieve(url,file)
  return hashlib.sha256(file.read_bytes()).hexdigest()
 url='https://ebible.org/Scriptures/engwebp_vpl.zip'
 info.append(['bible','World English Bible • 66 books',url,read(bible,url),[]])
 lines=zipfile.ZipFile(bible).read('engwebp_vpl.txt').decode().splitlines()
 import itertools
 for bk,chunk in itertools.groupby(lines,lambda l:l.split()[0]):
  rows+=list(windows('bible','WEB',((b+' '+n,t) for b,n,t in (l.split(' ',2) for l in chunk))))
 for key,name,num,ranges in sources:
  path=raw/f'{num}.txt';url=f'https://www.gutenberg.org/cache/epub/{num}/pg{num}.txt'
  info.append([key,name,url,read(path,url),ranges])
  ls=path.read_text(encoding='utf-8-sig').splitlines()
  if key=='quran':assert sum(s.startswith('SURA') for s in ls)==114
  for a,b in ranges:rows.extend(windows(key,num,section(key,ls,a,b)))
 def save(name,obj):
  d=json.dumps(obj,ensure_ascii=False,indent=1)
  p=Path(name)
  if p.exists() and p.read_text()!=d:raise ValueError('Source or extraction changed: '+name)
  p.write_text(d)
 save('sources.json',info)
 # Exact full-window duplicates removed before evaluation.
 seen=set();clean=[]
 for r in rows:
  k=' '.join(r[-2:]).lower()
  if k not in seen:clean.append(r);seen.add(k)
 save('passages.json',clean)
 from collections import Counter
 print(len(rows),len(clean),Counter(r[0] for r in clean))
if __name__=='__main__':make()
