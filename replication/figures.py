from report import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#677485','xtick.color':'#253348','ytick.color':'#253348'})
teal,red,grey='#00695d','#b43c20','#4d608f'
fig,axes=plt.subplots(1,2,figsize=(6.7,2.63),sharey=True)
for i,(ax,task) in enumerate(zip(axes,['rot','twist'])):
    df=pd.read_csv(root/(task+'.csv'))
    v,phi=scores(df)
    for j,b in enumerate([1,2,4,8]):
        for k,(vec,c,label,mark) in enumerate([(v[b]-v[0],red,'Added first','o'),(phi[b],grey,'Order average','D'),(v[15]-v[15-b],teal,'Added last','s')]):
            mean,lo,hi=ci(vec)
            ax.errorbar([mean],[3-j+.21*(1-k)],xerr=[[mean-lo],[hi-mean]],color=c,fmt=mark,ms=4,elinewidth=1.3,capsize=2,label=label if not j else None)
    ax.axvline(0,lw=.7,color='black',alpha=.7)
    ax.set_xlim(-.22,.58)
    ax.set_xticks([-.2,0,.2,.4])
    ax.set_title(['(a) Rotations','(b) Twists'][i],loc='left',weight='bold',fontsize=10)
    ax.set_xlabel('Change in endpoint distance')
    ax.grid(axis='x',alpha=.2)
axes[0].set_yticks([3,2,1,0],['A   First head','B   Second head','H   Hidden','S   State'])
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
fig.tight_layout(rect=[0,.11,1,1],pad=.45)
fig.savefig(root/'paths.pdf')
fig,axes=plt.subplots(1,2,figsize=(6.7,2.34))
d=pd.read_csv(root/'rot.csv')
l=d.groupby('code').mean()
for ax,k,title in zip(axes,['error','memory'],['(a) Error on this query','(b) RMSE on stored examples']):
    codes=[0,15,16]
    for r in d.groupby(['seed','code'])[k].mean().unstack()[codes].to_numpy():
        ax.plot(range(3),r,lw=.56,color='#8796af',alpha=.3)
    ax.plot(range(3),l.loc[codes,k],color='#414860',lw=1.2)
    ax.scatter(range(3),l.loc[codes,k],s=30,c=[grey,red,teal],zorder=4)
    ax.set_xlim(-.31,2.31)
    ax.set_ylim(bottom=0)
    ax.set_xticks(range(3),['Replay','Agreement','Preserved'])
    ax.set_title(title,loc='left',weight='bold',fontsize=10)
    ax.grid(axis='y',alpha=.2)
fig.tight_layout(pad=.5)
fig.savefig(root/'preserve.pdf')
