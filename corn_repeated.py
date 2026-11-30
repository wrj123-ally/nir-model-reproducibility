"""Repeat paired Corn hold-out, with all tuning inside each development set."""
import analysis as base
from analysis import np, plt, KFold, train_test_split, pls, snv, pds, rmse

def main():
    source, target, y = base.corn_data()
    base.RESULTS = base.ROOT / 'repeated_results'
    base.RESULTS.mkdir(exist_ok=True)
    metrics, cv, splits = [], [], []
    for repeat in range(30):
        seed = base.SEED + repeat
        dev, test = map(np.sort, train_test_split(np.arange(80), test_size=20, random_state=seed))
        selected = dev[base.ks_order(source[dev])]
        folds = list(KFold(5, shuffle=True, random_state=seed).split(dev))
        assert not (set(test) & set(selected))
        splits.extend([seed, i+1, 'test' if i in test else 'development',
                       next((k+1 for k, (_, va) in enumerate(folds) if i in dev[va]), ''),
                       next((k+1 for k, s in enumerate(selected) if s == i), '')]
                      for i in range(80))
        for space, transform in [('raw', np.asarray), ('SNV', snv)]:
            xs, xt = transform(source), transform(target)
            conditions = [('source',0,0,xs[test]), ('direct',0,0,xt[test])]
            conditions.extend(('PDS', n, width, pds(xt[selected[:n]], xs[selected[:n]], xt[test], width))
                              for n in base.SIZES for width in base.WIDTHS)
            for j, name in enumerate(base.ANALYTES):
                response = y[:, j]
                fold_loss = []
                for tr, va in folds:
                    xtr, xva = xs[dev[tr]], xs[dev[va]]
                    model = pls(xtr, response[dev[tr]], 40)
                    components = (xva - xtr.mean(axis=0)) @ model.x_rotations_
                    path = np.cumsum(components * model.y_loadings_.ravel(), axis=1) + model.intercept_
                    if repeat == 0:
                        for lv in (1, 15, 40):
                            np.testing.assert_allclose(path[:, lv-1],
                                pls(xtr,response[dev[tr]],lv).predict(xva).ravel(), atol=1e-8)
                    fold_loss.append(np.mean((path - response[dev[va],None])**2, axis=0))
                mean = np.mean(fold_loss, axis=0)
                se = np.std(fold_loss, axis=0, ddof=1) / np.sqrt(5)
                best = np.argmin(mean)
                lv = np.flatnonzero(mean <= mean[best]+se[best])[0]+1
                cv.extend([seed, space, name, k+1, mean[k], se[k], k == best, k+1 == lv] for k in range(40))
                model = pls(xs[dev], response[dev], lv)
                for mode, n, width, matrix in conditions:
                    pred = model.predict(matrix).ravel()
                    metrics.append([seed, space, name, mode, n, width, lv, best+1,
                                    rmse(response[test],pred), np.mean(pred-response[test])])
    base.write_csv('splits.csv',['seed','sample_id','role','fold','ks_rank'],splits)
    base.write_csv('cv.csv',['seed','space','analyte','lv','mean_mse','se_mse','min_mse','selected'],cv)
    base.write_csv('metrics.csv',['seed','space','analyte','condition','n','window','selected_lv','min_lv','rmsep','bias'],metrics)
    summary = []
    fig, axes = plt.subplots(4,2,figsize=(8,8),sharex=True,layout='constrained')
    levels = [(0,0,'source'),(0,0,'direct')]+[(n,7,'PDS') for n in base.SIZES]
    for j,name in enumerate(base.ANALYTES):
        for col,space in enumerate(('raw','SNV')):
            records = [r for r in metrics if r[1:3]==[space,name]]
            direct = np.array([r[8] for r in records if r[3]=='direct'])
            a = axes[j,col]
            a.set_title(f'{name} | {space}',loc='left')
            for i,(n,w,mode) in enumerate(levels):
                rows = [r for r in records if r[3:6]==[mode,n,w]]
                values = np.array([r[8] for r in rows])
                lo,med,hi = np.quantile(values,[.25,.5,.75])
                a.errorbar(i,med,yerr=[[med-lo],[hi-med]],fmt='o',capsize=3,color='#286090')
                summary.append([space,name,mode,n,w,lo,med,hi,np.sum(values<direct),
                                np.median([r[6] for r in rows]),sum(r[6]==40 for r in rows),
                                sum(r[7]==40 for r in rows)])
            a.grid(axis='y',alpha=.2)
            if col == 0:
                a.set_ylabel('RMSEP (pp)')
        top = max(axes[j,0].get_ylim()[1],axes[j,1].get_ylim()[1])
        for a in axes[j]:
            a.set_ylim(0, top)
    for a in axes[-1]:
        a.set_xticks(range(len(levels)),['Source','Direct','n=5','n=10','n=20','n=30'],fontsize=8)
    fig.savefig(base.RESULTS/'corn.png',dpi=245)
    base.write_csv('summary.csv',['space','analyte','condition','n','window','q1','median','q3',
                   'beats_direct','median_lv','selected40','minimum40'],summary)

if __name__ == '__main__':
    main()

