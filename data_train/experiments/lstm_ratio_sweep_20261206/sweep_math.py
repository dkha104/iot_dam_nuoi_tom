"""Pure, predeclared metrics and knee heuristic for the offline sweep."""
import numpy as np

def sample_count(real_count, ratio_percent):
    if real_count<1 or not 0<=ratio_percent<=100:raise ValueError('Invalid count/ratio')
    return int(round(real_count*ratio_percent/100.))

def balanced_score(real_mae, synthetic_mae, reference_real, reference_synthetic):
    if min(reference_real,reference_synthetic)<=0:raise ValueError('Nonpositive denominator')
    return float(.5*(real_mae/reference_real+synthetic_mae/reference_synthetic))

def event_metrics(actual_rise,predicted_rise,threshold=.5):
    a=np.asarray(actual_rise)>=threshold;p=np.asarray(predicted_rise)>=threshold
    tp=int((a&p).sum());fp=int((~a&p).sum());fn=int((a&~p).sum());tn=int((~a&~p).sum())
    return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,'recall':tp/(tp+fn) if tp+fn else None,
            'precision':tp/(tp+fp) if tp+fp else None,'fpr':fp/(fp+tn) if fp+tn else None}

def normal_feasible(maes,reference_maes,fpr,reference_fpr,tolerance=0.):
    return bool(np.all(np.asarray(maes)<=np.asarray(reference_maes)*(1+tolerance)+1e-12)
                and fpr<=reference_fpr+1e-12)

def pareto_knee(ratios,real_maes,synthetic_maes,min_distance=.05):
    ratios=np.asarray(ratios);a=np.column_stack([real_maes,synthetic_maes]).astype(float)
    if not np.isfinite(a).all():raise ValueError('Nonfinite objective')
    keep=[i for i in range(len(a)) if not any(np.all(a[j]<=a[i]) and np.any(a[j]<a[i]) for j in range(len(a)))]
    keep=sorted(keep,key=lambda i:(a[i,0],a[i,1],ratios[i]))
    # Equal objective pairs do not create artificial bends.
    unique=[]
    for i in keep:
        if not unique or not np.array_equal(a[i],a[unique[-1]]):unique.append(i)
    keep=unique
    out={'pareto_ratios':[int(ratios[i]) for i in keep],'knee_ratio':None,'max_normalized_chord_distance':0.,'reason':'Fewer than three Pareto points'}
    if len(keep)<3:return out
    front=a[keep];span=np.ptp(front,axis=0)
    if min(span)<=0:return out
    z=(front-front.min(axis=0))/span
    dist=(1-z[:,0]-z[:,1])/np.sqrt(2.)
    candidates=range(1,len(keep)-1)
    k=max(candidates,key=lambda j:dist[j]);d=float(dist[k])
    out.update(max_normalized_chord_distance=d,reason='No sufficiently strong positive bend')
    if d>=min_distance:out.update(knee_ratio=int(ratios[keep[k]]),reason='Largest positive interior distance below normalized endpoint chord')
    return out
