"""Report and plot paired comparisons, using simulated worlds as resampling units."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#677485','xtick.color':'#253348','ytick.color':'#253348'})
root=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
read=lambda name:pd.read_csv(root/(name+'.csv'))
def pair(x,y):
    assert len(x)==len(y)==50 and x.index.equals(y.index)
    d=(x-y).to_numpy()
    ci=np.percentile(np.random.default_rng(1234).choice(d,(5000,50)).mean(axis=1),[2.5,97.5])
    print(f'{x.name} minus {y.name}: mean {d.mean():.6f}, interval {ci}, positive {sum(d>0)}')
sets=[pd.concat([read('training'),read('linear').assign(mode='linear')]),read('twist')]
for data in sets:
    print(data.groupby('mode').agg(train=('train_rmse','mean'),single=('single_rmse','mean'),
          test=('test_rmse','mean'),median=('test_rmse','median'),hit=('hit','mean')))
    v=data.pivot(index='seed',columns='mode',values='test_rmse')
    for a,b in [('blocked','mutual'),('mutual','equal'),('six_shared','equal'),('equal','linear')]:pair(v[a],v[b])
for t in [read('inference').query("training=='equal'"),read('twist_adapt')]:
    print(t.groupby('mode')[['error','spread','recall_rmse']].mean())
    z=t.pivot(index=['seed','pair','point'],columns='mode',values=['error','spread'])
    print('error up spread down',sum((z.error.consensus>z.error.frozen)&(z.spread.consensus<z.spread.frozen)))
    v=z.error.groupby('seed').mean()
    pair(v.consensus,v.replay)
p=read('pathway')
p['condition']=p['mode']+' '+p.weight.astype(str)
print(p.groupby('condition')[['mid','radius','spread','error']].mean())
print('positive axial derivative',sum(p[p['mode']=='frozen'].radial>0))
for measure in ['mid','error']:
    w=p.groupby(['seed','condition'])[measure].mean().unstack()
    for a in ['0.1','1.0']:pair(w['full '+a],w['stop '+a])
fig,axes=plt.subplots(1,2,figsize=(6.7,2.68))
for i,(ax,df) in enumerate(zip(axes,sets)):
    v=df.pivot(index='seed',columns='mode',values='test_rmse')
    xx=np.arange(5)
    order=['blocked','mutual','equal','six_shared','linear']
    for j in range(50):
        ax.plot(xx,v[order].iloc[j],lw=.55,color='#77889b',alpha=.23)
    ax.plot(xx,v[order].median(),color='#006879',marker='o',lw=1.7,ms=4,label='Median')
    ax.scatter(xx,v[order].mean(),color='#be462b',marker='D',s=17,zorder=4,label='Mean')
    ax.set_xticks(xx,['Block','Learn','Equal','Shared','Linear'])
    ax.set_title(['(a) Rotations','(b) Nonlinear twists'][i],loc='left',fontsize=10,weight='bold')
    ax.grid(axis='y',alpha=.22)
    ax.set_ylim(-.05,2.2)
axes[0].set_ylabel('Held-out RMSE')
axes[1].legend(frameon=False,loc='upper right',ncol=2,fontsize=8)
fig.tight_layout(pad=.5)
fig.savefig(root/'worlds.pdf')
fig,axes=plt.subplots(1,2,figsize=(6.7,2.58))
for ax,name,label in zip(axes,['mid','error'],['Intermediate length','Endpoint distance']):
    v=p.groupby(['seed','condition'])[name].mean().unstack()
    for method,col,marker in [('full','#be462b','o'),('stop','#006879','s')]:
        cols=['replay 0.0',method+' 0.1',method+' 1.0']
        x=np.arange(3)+(-.023 if method=='full' else .023)
        y=v[cols].to_numpy()
        ci=np.percentile(y[np.random.default_rng(1234).integers(0,50,(5000,50))].mean(axis=1),[2.5,97.5],axis=0)
        ax.errorbar(x,y.mean(axis=0),yerr=np.abs(ci-y.mean(axis=0)),marker=marker,ms=4,capsize=3,lw=1.5,color=col,label='Full' if method=='full' else 'Detached')
    ax.set_xticks(range(3),['0','0.1','1'])
    ax.set_xlabel('Agreement weight')
    ax.grid(axis='y',alpha=.25)
    ax.set_xlim(-.17,2.17)
    ax.set_title(label,loc='left',weight='bold',fontsize=10)
axes[0].legend(frameon=False,fontsize=8,loc='lower left')
fig.tight_layout(pad=.6)
fig.savefig(root/'pathway.pdf')
