"""Lossless model and training-local scaling artifacts."""
import numpy as np


def save_model(path,model,*,dual=None,certificate=None):
    w=model.coef_[0];bias=float(model.intercept_[0])
    nz=np.flatnonzero(w!=0)  # Lossless storage; no coefficient thresholding.
    dual=model.dual_ if dual is None else dual
    certificate=model.certificate_ if certificate is None else certificate
    np.savez_compressed(path,indices=nz,coef=w[nz],intercept=bias,
                        dual=dual,n_features=len(w))
    return {'path':path.name,'nonzero_coefficients':len(nz),'l1_norm':float(np.abs(w).sum()),
            'certificate':certificate,'history':getattr(model,'history_',[])}


def save_scaling(path, split):
    np.savez_compressed(path, train=split.train, test=split.test,
                        means=split.means, scales=split.scales)
