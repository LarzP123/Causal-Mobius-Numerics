"""Section 8: fraction of 4D samples whose non-isolated vertices form one connected component of the
comparability graph (so that reduced b_0 = number of isolated vertices). Usage: python3 comparability_graph.py"""
import numpy as np
from scipy.sparse.csgraph import connected_components
from common_sprinkle import sprinkle_4d, order_4d
rng=np.random.default_rng(777)
for N in [60,150]:
    ok=0; S=1000
    for s in range(S):
        P,mask=sprinkle_4d(rng,N,1); R=order_4d(P,mask)[0]; m=mask[0]
        R=R[m][:,m]; C=R|R.T; iso=~C.any(1)
        nc,_=connected_components(C[~iso][:,~iso].astype(int),directed=False)
        ok+=(nc<=1)
    print(f"N={N}: fraction with one non-trivial component = {ok/S:.3f}")
