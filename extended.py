import csv
from collections import defaultdict
import analysis as b
from analysis import np, plt, pls, pds, snv, rmse, train_test_split, StratifiedKFold, PCA, balanced_accuracy_score, savgol_filter
from scipy.stats import beta

def main():
    b.RESULTS=b.ROOT/'extended_results'
    b.RESULTS.mkdir(exist_ok=True)
    source,target,y=b.corn_data()
    chosen=defaultdict(dict)
    with (b.ROOT/'repeated_results'/'cv.csv').open() as f:
        for r in csv.DictReader(f):
            for label, key in [('min','min_mse'),('1SE','selected')]:
                if r[key]=='True':
                    chosen[int(r['seed']),r['space'],r['analyte']][label]=int(r['lv'])
    records=[]
    for i in range(30):
        seed=b.SEED+i
        dev,test=map(np.sort,train_test_split(np.arange(80),test_size=20,random_state=seed))
        ks=dev[b.ks_order(source[dev])]
        rng=np.random.default_rng(seed)
        orders=[('KS',0,ks)]+[('random',j+1,rng.permutation(dev)) for j in range(10)]
        for space,transform in [('raw',np.asarray),('SNV',snv)]:
            xs,xt=transform(source),transform(target)
            scenarios=[('source','none',0,0,0,xs[test]),('direct','none',0,0,0,xt[test])]
            for sampling,j,order in orders:
                for n in b.SIZES:
                    idx=order[:n]
                    scenarios.append(('slope_bias',sampling,j,n,0,idx))
                    try:
                        for ridge in ((1e-5,1e-4,1e-3) if sampling=='KS' and n==20 else (1e-4,)):
                            b.RIDGE=ridge
                            scenarios.append(('PDS',sampling,j,n,ridge,pds(xt[idx],xs[idx],xt[test],7)))
                    finally:
                        b.RIDGE=1e-4
            for k,analyte in enumerate(b.ANALYTES):
                for rule,lv in chosen[seed,space,analyte].items():
                    model=pls(xs[dev],y[dev,k],lv)
                    direct=model.predict(xt[test]).ravel()
                    for mode,sampling,j,n,ridge,matrix in scenarios:
                        if mode=='slope_bias':
                            x=model.predict(xt[matrix]).ravel()
                            slope,intercept=np.linalg.lstsq(np.column_stack([x,np.ones(n)]),y[matrix,k],rcond=None)[0]
                            pred=slope*direct+intercept
                        else:
                            pred=model.predict(matrix).ravel()
                        actual=y[test,k]
                        records.append([seed,space,analyte,rule,lv,mode,sampling,j,n,ridge,rmse(actual,pred),np.mean(pred-actual)])
    b.write_csv('corn_extended.csv',['seed','space','analyte','rule','lv','mode','sampling','draw','n','ridge','rmsep','bias'],records)
    plot_corn(records)
    herb()

def plot_corn(records):
    fig,axes=plt.subplots(4,2,figsize=(8,8),sharex=True,layout='constrained')
    for k,analyte in enumerate(b.ANALYTES):
        limits=[]
        for j,space in enumerate(('raw','SNV')):
            a=axes[k,j]
            group=[r for r in records if r[1:4]==[space,analyte,'1SE']]
            for method,color in [('direct','#a62838'),('source','#777777')]:
                m=np.median([r[10] for r in group if r[5]==method])
                a.axhline(m,color=color,linestyle='--',label=method)
            for n in b.SIZES:
                for mode,sampling,offset,color,label in [
                    ('PDS','KS',-.65,'#286090','KS PDS'),('PDS','random',0,'#19836b','Random PDS'),
                    ('slope_bias','KS',.65,'#ad681b','KS slope/bias')]:
                    sub=[r for r in group if r[5:7]==[mode,sampling] and r[8]==n and r[9] in (0,1e-4)]
                    vals=[np.median([r[10] for r in sub if r[0]==seed]) for seed in sorted({r[0] for r in sub})]
                    lo,mid,hi=np.quantile(vals,[.25,.5,.75])
                    a.errorbar(n+offset,mid,yerr=[[mid-lo],[hi-mid]],fmt='o',capsize=3,color=color,label=label if n==5 else None)
            a.set_title(f'{analyte} | {space}',loc='left')
            a.grid(axis='y',alpha=.2)
            a.set_yscale('log')
            limits.append(a.get_ylim())
            if j==0:
                a.set_ylabel('RMSEP (pp, log scale)')
        for a in axes[k]:
            a.set_ylim(min(lo for lo, _ in limits),max(hi for _, hi in limits))
    axes[0,1].legend(fontsize=6,ncol=2,frameon=False)
    for a in axes[-1]:
        a.set_xticks(b.SIZES)
        a.set_xlabel('Paired transfer samples')
    fig.savefig(b.RESULTS/'corn.png',dpi=300)
    plt.close(fig)

def herb():
    _,raw,y,ids=b.glehniae_data()
    keys=defaultdict(list)
    for i,row in enumerate(raw):
        keys[row.tobytes()].append(i)
    keep=[idx[0] for idx in keys.values() if len(set(y[idx]))==1]
    x=savgol_filter(snv(raw[keep]),11,2,deriv=1,delta=4,axis=1,mode='interp')
    y=y[keep]
    def fit(dev,test,labels,seed):
        cv=np.empty((len(dev),10))
        for tr,va in StratifiedKFold(5,shuffle=True,random_state=seed).split(x[dev],labels[dev]):
            train=dev[tr]
            model=pls(x[train],labels[train],10)
            components=(x[dev[va]]-x[train].mean(axis=0))@model.x_rotations_
            cv[va]=np.cumsum(components*model.y_loadings_.ravel(),axis=1)+model.intercept_
        lv=np.argmax([balanced_accuracy_score(labels[dev],cv[:,k]>=.5) for k in range(10)])+1
        pred=pls(x[dev],labels[dev],lv).predict(x[test]).ravel()>=.5
        return lv,int(np.sum(pred==labels[test])),balanced_accuracy_score(labels[test],pred)
    rec=[]
    for i in range(30):
        seed=b.SEED+i
        dev,test=map(np.sort,train_test_split(np.arange(len(y)),test_size=44,stratify=y,random_state=seed))
        rec.append([seed,*fit(dev,test,y,seed)])
        if i==0:
            d0,t0=dev,test
    rng=np.random.default_rng(b.SEED)
    perm=[]
    for i in range(199):
        labels=y.copy()
        labels[d0]=rng.permutation(y[d0])
        labels[t0]=rng.permutation(y[t0])
        perm.append([i+1,*fit(d0,t0,labels,b.SEED)])
    b.write_csv('herb_repeat.csv',['seed','lv','correct','balanced_accuracy'],rec)
    b.write_csv('herb_permutation.csv',['draw','lv','correct','balanced_accuracy'],perm)
    score=rec[0][2]
    print('herb',rec[0],min(r[2] for r in rec),max(r[2] for r in rec),beta.ppf(.025,score,45-score),
          (1+sum(r[3]>=rec[0][3] for r in perm))/200)
    pca=PCA(n_components=2,svd_solver='full')
    xy=pca.fit_transform(x[d0])
    f,a=plt.subplots(figsize=(6,3.4),layout='constrained')
    for label,color,legend in [(0,'#ad681b','Adulterant'),(1,'#286090','Glehniae Radix')]:
        q=y[d0]==label
        a.scatter(*xy[q].T,s=18,alpha=.75,color=color,label=legend)
    a.set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',
          ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    a.legend(frameon=False)
    f.savefig(b.RESULTS/'herb.png',dpi=300)
    plt.close(f)

if __name__=='__main__':
    main()


