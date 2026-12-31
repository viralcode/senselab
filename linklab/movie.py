import numpy as np,json,subprocess
from PIL import Image,ImageFont,ImageDraw
from pathlib import Path
from scipy.io import wavfile
from functools import lru_cache
base=Path('site')
r=json.loads((base/'cases.js').read_text()[12:-1])[0]
imgs=[Image.open(base/'clips'/(str(i)+'.png')).convert('RGB').resize((192,192),Image.Resampling.NEAREST) for i in r['ids']]
muted=Image.open(base/'clips'/'8895m.png').convert('RGB').resize((280,280),Image.Resampling.NEAREST)
rate,wav=wavfile.read(base/'clips'/'clip0.wav')
sound=np.zeros(20*rate,dtype=np.int16)
for t in (1,2.4,4.4,8.2,12.8):
    start=int(rate*t)
    sound[start:start+len(wav)]=wav
wavfile.write('sample.wav',rate,sound)
@lru_cache(None)
def f(size,b=False):return ImageFont.truetype('/usr/share/fonts/truetype/artifacts/inter/Inter_'+('700Bold' if b else '400Regular')+'.ttf',size)
ink='#122e33';teal='#006054';light='#dcefe8';amber='#ae4a0a'
def frame(t):
    im=Image.new('RGB',(720,1152),'#f5f8f7')
    d=ImageDraw.Draw(im)
    def text(x,y,st,size=32,b=False,color=ink,a='mm'):
        while d.textlength(st,font=f(size,b))>652:size-=1
        d.text((x,y),st,font=f(size,b),anchor=a,fill=color)
    text(36,63,'Sense Lab',36,True,teal,'lm')
    text(684,63,'Jijo John (jijojohn.me)',23,False,ink,'rm')
    d.line((36,108,684,108),fill='#b2cdc4',width=2)
    text(360,172,'Which digit did you hear?' if t<11 else 'Can a voice fill the gap?',46,True)
    if t<11:
        stage=0 if t<6 else 1 if t<7.3 else 4
        a=np.array(r['scores'][stage]);a=a/a.sum()
        text(360,248,'Listen and choose an image.' if t<3.6 else ['10 scenes','50 scenes','','','2,500 scenes'][stage]+' seen in training',31,True,teal)
        for i,(x,img) in enumerate(zip((132,360,588),imgs)):
            c=teal if i==0 else amber
            chosen=i==a.argmax() and t>=3.6
            if chosen:d.rounded_rectangle((x-104,329,x+104,537),14,fill=c)
            im.paste(img,(x-96,337))
            text(x,580,'ABC'[i],36,True)
            if t>=3.6:
                text(x,655,str(round(100*a[i]))+'%',42,True,c if chosen else ink)
                d.rounded_rectangle((x-94,705,x+94,722),8,fill='#d3dfdb')
                d.rounded_rectangle((x-94,705,x-94+int(188*a[i]),722),5,fill=c if chosen else '#7b9692')
        if t<3.6:
            line1='One voice. Three choices.'
            line2='The model gets no pointer to the answer.'
        else:
            line1='The model picks '+['A','B','C'][a.argmax()]+'.'
            line2='It favors the 8. The speaker said “zero.”' if stage==0 else 'Now it links “zero” to the right image.'
            text(360,754,'Relative scores for this example',22)
    else:
        im.paste(muted if t<15 else imgs[0].resize((280,280),Image.Resampling.NEAREST),(220,289))
        text(360,635,'Vision alone guesses 5.' if t<15 else 'The original image is a 0.',35,True)
        text(360,711,'With the recording, it guesses 0.' if t>=12.8 else 'Listen again.',34,True,teal)
        line1='The original sight + sound test' if t<16.5 else '92.4% on new three-way tests'
        line2='This example uses explicit sound–image pairs.' if t<16.5 else 'A simpler voting method got 93.1%.'
    d.rounded_rectangle((28,806,692,963),25,fill=light)
    text(360,853,line1,34,True,teal)
    text(360,915,line2,27)
    text(360,1010,'MNIST  •  Free Spoken Digit Dataset 1.0.10',23)
    text(360,1047,'Z. Jackson et al.  •  0_george_0.wav  •  CC BY-SA 4.0',21)
    text(360,1083,'github.com/Jakobovski/free-spoken-digit-dataset',20)
    d.rectangle((0,1136,int(720*t/20),1152),fill=teal)
    return im
cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','720x1152','-r','12','-i','pipe:0','-i','sample.wav','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-c:a','aac','-ar','44100','-b:a','96k','-movflags','+faststart','-metadata','comment=Voice by george, Z. Jackson et al. FSDD v1.0.10, CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/ . Original sample repeated.','SenseLab.mp4']
proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
for i in range(240):
    im=frame(i/12)
    if i in (52,100,169):im.resize((360,576)).save('scene%d.png'%i)
    proc.stdin.write(im.tobytes())
proc.stdin.close()
assert proc.wait()==0
