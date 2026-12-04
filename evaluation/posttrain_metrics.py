"""Sample-based trajectory scores in metres; no model likelihood claims."""
import numpy as np
try:
    from scipy.spatial.distance import pdist
except ImportError:
    def pdist(x):
        i,j=np.triu_indices(len(x),1)
        return np.linalg.norm(x[i]-x[j],axis=1)


def kde_nll(predictions, target, bandwidth):
    """Time-marginal isotropic Gaussian KDE, averaged over forecast times.

    predictions: K,T,D; target: T,D. Density has units metre**(-D).
    This is not a joint trajectory likelihood or an exact model likelihood.
    """
    p = np.asarray(predictions, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if (bandwidth <= 0 or p.ndim!=3 or y.ndim!=2 or not len(p) or
            p.shape[1:] != y.shape or not np.isfinite(p).all() or not np.isfinite(y).all()):
        raise ValueError('Invalid KDE shapes, bandwidth, or samples')
    squared = ((p-y[None]) / bandwidth)**2
    log_kernel = -.5*squared.sum(-1)-y.shape[-1]*np.log(bandwidth*np.sqrt(2*np.pi))
    maximum=log_kernel.max(0)
    return -(maximum+np.log(np.exp(log_kernel-maximum).sum(0))-np.log(len(p))).mean()


def energy(predictions, target):
    """Empirical-distribution Energy Score using all ordered pairs, including self.

    Flatten whole trajectories and divide coordinates by sqrt(T); scores remain
    in metres and use trajectory RMS distance. The V-statistic is deliberately
    used (the empirical forecast distribution), with finite-K bias documented.
    """
    p = np.asarray(predictions, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    flat = p.reshape(len(p), -1)/np.sqrt(p.shape[1])
    truth = y.reshape(-1)/np.sqrt(p.shape[1])
    return np.linalg.norm(flat-truth, axis=1).mean()-pdist(flat).sum()/len(p)**2


def scores(predictions, target, hxy=500., hz=100.):
    """One window, K,T,3 samples and T,3 truth, all in metres."""
    p = np.asarray(predictions, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    e = np.linalg.norm(p[...,:2]-y[None,...,:2], axis=-1)
    z = np.abs(p[...,2]-y[None,...,2])
    result = dict(meanADE=e.mean(), meanFDE=e[:,-1].mean(), minADE=e.mean(1).min(),
                  minFDE=e[:,-1].min(), verticalADE=z.mean(), verticalFDE=z[:,-1].mean(),
                  verticalMinADE=z.mean(1).min(), verticalMinFDE=z[:,-1].min(),
                  horizontalKDE_NLL=kde_nll(p[...,:2],y[...,:2],hxy),
                  verticalKDE_NLL=kde_nll(p[...,2:],y[...,2:],hz),
                  horizontalEnergy=energy(p[...,:2],y[...,:2]),
                  verticalEnergy=energy(p[...,2:],y[...,2:]))
    centre=p.mean(0)
    result.update(ensembleMeanADE=np.linalg.norm(centre[:,:2]-y[:,:2],axis=-1).mean(),
                  ensembleMeanFDE=np.linalg.norm(centre[-1,:2]-y[-1,:2]),
                  ensembleMeanVerticalADE=abs(centre[:,2]-y[:,2]).mean(),
                  ensembleMeanVerticalFDE=abs(centre[-1,2]-y[-1,2]))
    for prefix, points, truth in [('horizontal',p[...,:2],y[...,:2]),('vertical',p[...,2:],y[...,2:])]:
        centre=points.mean(0)
        radius=np.linalg.norm(points-centre[None],axis=-1)
        truth_radius=np.linalg.norm(truth-centre,axis=-1)
        diversity=[pdist(points[:,t]).mean() if len(p)>1 else 0. for t in range(p.shape[1])]
        result[prefix+'Diversity']=np.mean(diversity)
        result[prefix+'TrajectoryDiversity']=pdist(points.reshape(len(p),-1)/np.sqrt(points.shape[1])).mean() if len(p)>1 else 0.
        result[prefix+'Spread']=radius.mean()
        for level in [50,80,90,95]:
            q=np.quantile(radius,level/100,axis=0)
            result[f'{prefix}Coverage{level}']=np.mean(truth_radius<=q)
            result[f'{prefix}Radius{level}']=q.mean()
    return {k:float(v) for k,v in result.items()}


def constant_velocity(observed, times):
    """Use stored cutoff vx,vy,vz, not fitted future points; K=1 point forecast."""
    obs=np.asarray(observed)
    return obs[-1,:3]+np.asarray(times)[:,None]*obs[-1,3:6]


def clustered_difference(a,b,aircraft,seed=931,n_boot=2000):
    """Paired window-weighted difference a-b, resampling whole aircraft clusters."""
    d=np.asarray(a)-np.asarray(b)
    groups,inverse=np.unique(aircraft,return_inverse=True)
    counts=np.bincount(inverse)
    sums=np.bincount(inverse,weights=d)
    rng=np.random.default_rng(seed)
    draws=rng.integers(0,len(groups),(n_boot,len(groups)))
    bootstrap=sums[draws].sum(1)/counts[draws].sum(1)
    return dict(difference=float(d.mean()),ci_low=float(np.quantile(bootstrap,.025)),
                ci_high=float(np.quantile(bootstrap,.975)),aircraft=len(groups),samples=len(d))
