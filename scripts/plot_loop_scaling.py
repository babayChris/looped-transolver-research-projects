"""Plot the loop extrapolation check and its hidden-state diagnostic."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).resolve().parents[1]/'output/test-time-looping/scaling'
results = json.loads((out/'scaling.json').read_text())
blue, red, teal, dark, gray = '#2258A0', '#BA421C', '#087E72', '#172F44', '#536679'
plt.rcParams.update({'text.color':dark, 'font.size':10.5, 'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.spines.left':False, 'axes.edgecolor':'#BDCAD1', 'axes.labelcolor':gray,
                     'xtick.color':gray,'ytick.color':gray, 'axes.titleweight':'bold'})
fig, axes=plt.subplots(1,2,figsize=(12.8,5.65))
fig.subplots_adjust(left=.068,right=.845,top=.71,bottom=.21,wspace=.32)
fig.text(.025,.925,'Extra loops reduce the relative update while prediction error grows',
         fontsize=18.5,weight='bold')
fig.text(.026,.855,'Looped Transolver  /  Darcy 33×33  /  contrast 4  /  three training seeds  /  training depths 1–8',fontsize=11,color=gray)
for ax in axes:
    ax.grid(axis='y',color='#DEE6EB',linewidth=.75)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
    ax.set_xlabel('Inference loops',labelpad=9)
    ax.set_xscale('log',base=2)
a,b=axes
a.set_title('Mean relative L2 error',loc='left',pad=13)
curve=results['loops']['LRI']['c4_g33']['actual']
x=np.array([int(k) for k in curve])
y=np.array(list(curve.values()))*100
a.axvspan(1,8,color='#E9F2F6',zorder=-2)
a.text(1.16,10.2,'Training range',color=gray,fontsize=9)
a.plot(x,y,color=red,marker='o',lw=2.6,ms=6,clip_on=False,zorder=4)
a.plot(x,np.exp(np.polyval(np.polyfit(np.log(x[:4]),np.log(y[:4]),1),np.log(x))),color=blue,lw=2,ls='--')
a.set(xlim=(1,64),ylim=(0,11),xticks=x,xticklabels=x,yticks=range(0,11,2),yticklabels=[f'{i}%' for i in range(0,11,2)])
a.text(8,7.6,'Observed',color=red,weight='bold')
a.text(3.4,1.28,'Fit to loops 1–8',color=blue,weight='bold')
a.annotate('6.07%',(32,y[-2]),xytext=(-8,10),textcoords='offset points',ha='right',color=red,weight='bold')
a.annotate('2.11%',(32,2.11),xytext=(0,-19),textcoords='offset points',ha='center',color=blue,weight='bold')
b.set_title('Change relative to loop 64',loc='left',pad=13)
with np.load(out/'traces.npz') as f:
    vals=f['LRI/c4_g33'].mean((0,1),dtype=float)[63:]
vals/=vals[0].copy()
b.set_yscale('log',base=2)
ticks=[.25,.5,1,2,4]
b.set(ylim=(.19,5.4),xlim=(64,256),yticks=ticks,yticklabels=[f'{i}×' for i in ticks],
      xticks=[64,96,128,192,256],xticklabels=[64,96,128,192,256])
for i,label,color in [(0,'State norm',blue),(1,'Update norm',gray),(2,'Relative update',teal),(3,'Error',red)]:
    b.plot(np.arange(64,257),vals[:,i],lw=2.6,color=color)
    b.annotate(f'{label}  {vals[-1,i]:.2f}×',(256,vals[-1,i]),xytext=(9,0),textcoords='offset points',va='center',
               color=color,weight='bold',fontsize=10)
fig.text(.026,.048,'Left · 200 original cases, four noise draws.    Right · 32 fresh geometries, noise off. Each panel uses the original shared model (LRI).',color=gray,fontsize=10)
fig.savefig(out/'loop-scaling.png',dpi=160)
