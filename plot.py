"""Plot saved evaluations; every curve is computed from the run's forecasts."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from atomic_forecasting.artifacts import load_artifact
from atomic_forecasting.evaluation import summarize


def make_figures(folder):
    folder = Path(folder)
    results = {m:load_artifact(folder/f'evaluation_{m}') for m in ('A','B')
               if (folder/f'evaluation_{m}.json').exists()}
    if not results:
        raise FileNotFoundError('Run evaluate first.')
    destination = folder/'figures'
    destination.mkdir(exist_ok=True)
    names={'A':'Ex-post repair','B':'Martingale kernel'}
    colors={'A':'#ad6145','B':'#21647b'}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    first=next(iter(results.values()))
    budget=first['cfg']['J']; reference=first['cfg']['J_hi']
    summary={m:summarize(data) for m,data in results.items()}
    def curve(mode,key):
        rows=[r for r in summary[mode] if r['metric']==key]
        return np.array([r['horizon'] for r in rows]),np.array([r['mean'] for r in rows]),np.array([r['se'] for r in rows])
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(destination/f'{name}.pdf',bbox_inches='tight')
        fig.savefig(destination/f'{name}.png',dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for axis,metric,label in zip(axes,['pricing','w2'],['Call-price RMSE','Log-price Wasserstein distance']):
        for mode in results:
            h,y,se=curve(mode,f'{metric}_model')
            axis.plot(h,y,label=names[mode],color=colors[mode])
            axis.fill_between(h,y-se,y+se,color=colors[mode],alpha=.15)
        mode=next(iter(results))
        baseline_keys=[('matched',f'RW-{budget}'),('reference',f'RW-{reference}')]
        if metric=='pricing': baseline_keys.append(('full','RW-full'))
        else: baseline_keys += [('encoder','Target-date encoder'),('optimal','Optimal quantization')]
        for key,title in baseline_keys:
            h,y,_=curve(mode,f'{metric}_{key}');axis.plot(h,y,'--',lw=1,label=title)
        axis.set(xlabel='Forecast horizon (days)',ylabel=label)
        axis.legend(fontsize=8)
    save(fig,'forecast_errors')
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for axis,metric,baseline,label in zip(axes,['pricing','w2'],['full','reference'],['Pricing skill vs RW-full (%)',f'Wasserstein skill vs RW-{reference} (%)']):
        for mode in results:
            h,y,se=curve(mode,f'{metric}_skill_{baseline}')
            axis.plot(h,y,label=names[mode],color=colors[mode]);axis.fill_between(h,y-se,y+se,color=colors[mode],alpha=.15)
        axis.axhline(0,color='gray',lw=.7);axis.set(xlabel='Forecast horizon (days)',ylabel=label);axis.legend(fontsize=8)
    save(fig,'forecast_skill')
    maturities=sorted({r['maturity'] for r in first['records']})
    horizon=max(r['horizon'] for r in first['records'])
    fig,axes=plt.subplots(1,len(maturities),figsize=(4*len(maturities),3.5),squeeze=False)
    for ax,maturity in zip(axes[0],maturities):
        for mode,data in results.items():
            selected=[r for r in data['records'] if r['horizon']==horizon and r['maturity']==maturity]
            error=np.sqrt(np.mean([(r['call_model']-r['target_call'])**2 for r in selected],axis=0))
            ax.plot(selected[0]['strikes'],error,label=names[mode],color=colors[mode])
        selected=[r for r in first['records'] if r['horizon']==horizon and r['maturity']==maturity]
        error=np.sqrt(np.mean([(r['call_full']-r['target_call'])**2 for r in selected],axis=0))
        ax.plot(selected[0]['strikes'],error,'--',color='gray',label='RW-full')
        ax.set(title=f'{maturity} days; horizon {horizon}',xlabel='Normalized strike',ylabel='RMSE');ax.legend(fontsize=8)
    save(fig,'strike_profiles')
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for mode,data in results.items():
        hs=sorted({r['horizon'] for r in data['diagnostics']})
        margin=[min(r['calendar_post'] for r in data['diagnostics'] if r['horizon']==h) for h in hs]
        repair=[100*np.mean([r['repair_active'] for r in data['diagnostics'] if r['horizon']==h]) for h in hs]
        axes[0].plot(hs,margin,label=names[mode],color=colors[mode]);axes[1].plot(hs,repair,label=names[mode],color=colors[mode])
    axes[0].set(xlabel='Forecast horizon (days)',ylabel='Minimum calendar margin')
    axes[1].set(xlabel='Forecast horizon (days)',ylabel='Repair activation (%)')
    for ax in axes: ax.legend(fontsize=8)
    save(fig,'structural_diagnostics')
    return destination


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path,nargs='?',default=Path('outputs/paper'))
    print(make_figures(parser.parse_args().folder))
