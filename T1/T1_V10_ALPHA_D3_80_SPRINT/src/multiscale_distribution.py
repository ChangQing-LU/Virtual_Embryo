"""Pure source-side kernel and variogram diagnostics; never official H4 scores."""
from common import np
from scipy.spatial.distance import cdist
def kernel_distance(a,b):
    aa=cdist(a,a,'sqeuclidean');bb=cdist(b,b,'sqeuclidean');ab=cdist(a,b,'sqeuclidean')
    positive=aa[aa>0];gamma=1/(np.median(positive)+1e-9) if len(positive) else 1.
    # Biased nonnegative empirical embedding distance, appropriate for coupled
    # before/after risk diagnostics, explicitly different from official U MMD.
    return [float(np.exp(-gamma*s*aa).mean()+np.exp(-gamma*s*bb).mean()-2*np.exp(-gamma*s*ab).mean()) for s in (.25,.5,1,2,4)]
def pair_variogram(p,i,j,rows):
    out=np.empty(len(i))
    for lo in range(0,len(i),256):
        sl=slice(lo,lo+256);out[sl]=np.sqrt(abs(p[np.ix_(rows,i[sl])].astype(float)-p[np.ix_(rows,j[sl])].astype(float))).mean(0)
    return out
