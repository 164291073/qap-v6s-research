"""Render paper-ready panels from audit tables. Use percentage points throughout."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parent
def load(s):return pd.read_csv(ROOT/(s+'.csv'))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10.4,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8999a2',
    'ytick.color':'#294259','xtick.color':'#294259','axes.labelcolor':'#193049',
    'text.color':'#152e46','legend.frameon':False,'legend.fontsize':8.5,
    'pdf.fonttype':42,'svg.fonttype':'none','axes.titleweight':'bold'})
sea,red,blue,slate,gold='#007c74','#c25431','#244f82','#83969d','#cc921c'
fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(9.3,7.3))
fig.subplots_adjust(left=.105,right=.985,wspace=.33,hspace=.48,bottom=.10,top=.93)
for ax,title in zip((a,b,c,d),['A    Lookahead vs Bayesian baseline','B    Where the gain comes from',
                                       'C    Sensitivity to the price distribution','D    Signal-gated policy, net increment']):
    ax.set_title(title,loc='left',pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dbe3e7',lw=.55)
    ax.tick_params(length=3)
    ax.yaxis.set_major_locator(MaxNLocator(6))
A=load('effects').query("price=='variable'")
B=load('mechanism')
C=load('price_effects').query("dist=='v6'")
D=load('signal_certificate').query("dist=='shift' and beta==2").set_index('noise')
def line(ax,x,y,m,l,col,fill,lo=None,hi=None):
    if lo is not None:
        ax.vlines(x,lo,hi,color=col,linewidth=1.4)
    ax.plot(x,y,m,ms=5,lw=1.5,label=l,color=col,markeredgewidth=1.1,
            markerfacecolor=col if fill else 'white')
order=['clean','reg05','reg10']
for j,(batch,sym,col) in enumerate([('GPU','o',blue),('CPU','s',red)]):
    for h,beta in enumerate((2,3)):
        g=A[(A.batch==batch)&(A.beta==beta)].set_index(['dist','noise']).loc[[(dist,n) for dist in ['v6','shift'] for n in order]]
        x=np.arange(6)+.20*(j-.5)
        line(a,x,g.acc_lb_diff,sym,batch+', B='+str(32*beta),col,h==0,g.acc_lb_lo,g.acc_lb_hi)
a.set_ylim(0,.086)
a.axvline(2.5,color='#b2c0c9',ls='--',lw=.75)
a.set_xticks(np.arange(6),['0%','5%','10%']*2)
a.set_xlabel('V6 preview             Shifted preview')
a.set_ylabel('Expected accuracy gain (pp)')
a.legend(ncol=2,loc='upper left',columnspacing=1.5,handletextpad=.25,frameon=True,framealpha=1,edgecolor='none')
for j,beta in enumerate((2,3)):
    sub=B[B.beta==beta]
    for dist,marker in [('v6','o'),('shift','^')]:
        g=sub[sub.dist==dist].set_index('noise').loc[order]
        x=np.arange(3)+3*j
        for col,name in [(sea,'admission'),(red,'tree')]:
            b.plot(x,g[name+'_diff'],marker=marker,color=col,ls='-' if dist=='v6' else '--',lw=1.25,ms=4.5,
                   label=('Query' if name=='admission' else 'Read tree')+(' · V6' if dist=='v6' else ' · shift') if j==0 else None)
b.set_xticks(np.arange(6),['0%','5%','10%']*2)
b.set_ylim(0,.0525)
b.legend(ncol=2,loc='upper right',columnspacing=1,handletextpad=.5,frameon=True,framealpha=1,edgecolor='none')
b.axvline(2.5,color='#b2c0c9',ls='--',lw=.75)
b.set_xlabel('Budget 64                 Budget 96')
b.set_ylabel('Gain from one change (pp)')
x=np.arange(3)
for j,(beta,col) in enumerate([(2,blue),(3,sea)]):
    g=C[C.beta==beta].set_index('price').loc[['variable','same_mean','no2']]
    c.bar(x+.34*(j-.5),g['diff'],.32,label='B='+str(32*beta),color=col)
    c.vlines(x+.34*(j-.5),g.lo,g.hi,color='#111111',lw=1)
c.set_ylim(0,.55)
c.set_xticks(x,['2 / 4 / 6\nmean 3.8','3 / 4 / 6\nmean 3.8','4 / 6\nmean 4.4'])
c.set_xlabel('Available Q2 prices')
c.set_ylabel('Lookahead vs classical (pp)')
c.legend(loc='upper right')
x=np.arange(4)
g=D.loc[order+['wire02']]
d.axhline(0,color='#374d60',lw=.8)
d.bar(x-.17,g.original_pp,.32,color=slate,label='Unconditional')
d.bar(x+.17,g.delta_pp,.32,color=sea,label='Favorable signal')
d.set_ylabel('Signed net increment (pp)')
d.set_ylim(-.16,.28)
d.set_xticks(x,['0%','5%','10%','2% Z'])
d.set_xlabel('Oracle error, shifted preview, β=2')
d.legend(ncol=2,loc='upper right',columnspacing=.9)
for ext in ['png','pdf','svg']:
    fig.savefig(ROOT/('evidence.'+ext),dpi=600,bbox_inches='tight',pad_inches=.12)
plt.close(fig)
