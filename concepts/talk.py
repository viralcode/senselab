"""Local learning notebook. All memory is per session. Reader is optional."""
import sys,datetime,torch
from memory import load,features

def main():
    net=load();turns=[];reader=None
    if '--read' in sys.argv:
        from answer import init,generate,prompt
        reader=init()
    print('Type a statement or Speaker: statement. End a question with ?. /undo removes the last turn. /exit ends the session.')
    for raw in sys.stdin:
        s=raw.strip()
        if not s:continue
        if s=='/exit':break
        if s=='/undo':
            if turns:turns.pop()
            continue
        if s.endswith('?'):
            if not turns:
                print('No stored turns.');continue
            with torch.no_grad():
                x,a=features(turns,[s]);scores=net(x,a)[0]
            ids=scores.argsort(descending=True,stable=True)[:5].tolist()
            for i in sorted(ids):print('#'+str(i+1),turns[i]['speaker'],turns[i]['text'])
            if reader:
                print('Tentative answer:',generate(*reader,[prompt(reader[0],turns,ids,s)])[0])
            continue
        speaker,sep,statement=s.partition(':')
        if not sep:speaker,statement='User',s
        if statement.strip():
            turns.append(dict(session=1,date=str(datetime.date.today()),speaker=speaker.strip(),text=statement.strip()))
            print('Stored',len(turns))
if __name__=='__main__':main()
