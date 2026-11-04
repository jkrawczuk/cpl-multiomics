"""Fold-local variance/ANOVA ranking of the SAME fixed complete-QC pool."""
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


def rank_features(matrix,pool,train,y_train,method,chunk_size=4096):
    pool=np.asarray(pool,dtype=int);train=np.asarray(train,dtype=int)
    y=np.asarray(y_train)
    if method not in ('variance','anova') or len(y)!=len(train):raise ValueError('Invalid selector')
    if method=='anova' and set(np.unique(y))!={0,1}:raise ValueError('ANOVA requires both classes')
    scores=np.empty(len(pool),dtype=float)
    for start in range(0,len(pool),chunk_size):
        stop=min(start+chunk_size,len(pool))
        X=np.asarray(matrix[pool[start:stop]][:,train],dtype=float).T
        if not np.isfinite(X).all():raise ValueError('Nonfinite feature in complete QC pool')
        if method=='variance':score=X.var(axis=0)
        else:
            a=X[y==0];b=X[y==1]
            mean_a=a.mean(axis=0);mean_b=b.mean(axis=0)
            within=((a-mean_a)**2).sum(axis=0)+((b-mean_b)**2).sum(axis=0)
            between=len(a)*len(b)/len(X)*(mean_a-mean_b)**2
            score=np.divide(between*(len(X)-2),within,out=np.zeros_like(between),where=within>0)
            score[(within==0)&(between>0)]=np.inf
        scores[start:stop]=score
    order=np.lexsort((pool,-scores))
    return scores,order


def selected_indices(pool,order,k):
    if not isinstance(k,(int,np.integer)) or k<1:raise ValueError('k must be positive')
    return np.sort(np.asarray(pool)[np.asarray(order)[:min(k,len(pool))]])


class OmicsFeatureSelector(SelectorMixin, BaseEstimator):
    """Train-only top-k variance/ANOVA, with stable source-index ties.

    fit/transform use the sklearn sample-by-feature convention. fit_from_matrix
    uses the project's memory-mapped feature-by-patient convention, an eligible
    feature pool and training patient indices; it never scans held-out values
    for statistics. get_support(indices=True) always gives source column indices.
    Custom k is capped at the available pool size. Ranking occurs before scaling.
    """
    def __init__(self, k=2000, method='anova', chunk_size=4096):
        self.k = k
        self.method = method
        self.chunk_size = chunk_size

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.required = self.method == 'anova'
        return tags

    def _reset(self):
        for name in list(vars(self)):
            if name.endswith('_'):
                delattr(self, name)
        if not isinstance(self.k, (int,np.integer)) or self.k < 1:
            raise ValueError('k must be a positive integer')
        if self.method not in ('variance','anova'):
            raise ValueError('method must be variance or anova')
        if not isinstance(self.chunk_size, (int,np.integer)) or self.chunk_size < 1:
            raise ValueError('chunk_size must be a positive integer')

    def _labels(self, y, count):
        if self.method == 'variance':
            return np.zeros(count,dtype=int)
        if y is None:
            raise ValueError('ANOVA requires training labels')
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != count:
            raise ValueError('Training labels must match training rows')
        check_classification_targets(y)
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError('ANOVA requires exactly two classes')
        return (y == classes[1]).astype(int)

    def _rank(self, matrix, pool, train, y):
        scores, order = rank_features(matrix,pool,train,y,self.method,self.chunk_size)
        self.eligible_indices_ = pool.copy()
        self.eligible_scores_ = scores
        self.ranking_ = order
        self.selected_indices_ = selected_indices(pool,order,self.k)
        self.scores_ = np.full(self.n_features_in_,-np.inf)
        self.scores_[pool] = scores
        return self

    def fit(self, X, y=None):
        self._reset()
        X = validate_data(self,X,dtype=None,ensure_min_samples=2)
        labels = self._labels(y,len(X))
        return self._rank(X.T,np.arange(X.shape[1]),np.arange(len(X)),labels)

    def fit_from_matrix(self, matrix, pool, train, y_train=None):
        self._reset()
        if not hasattr(matrix,'shape') or len(matrix.shape) != 2:
            raise ValueError('Expected a feature-by-patient matrix')
        pool = np.asarray(pool)
        train = np.asarray(train)
        for name, values, limit in [('pool',pool,matrix.shape[0]),('train',train,matrix.shape[1])]:
            if (values.ndim != 1 or not np.issubdtype(values.dtype,np.integer) or len(values)==0
                or np.any(values<0) or np.any(values>=limit) or len(np.unique(values))!=len(values)):
                raise ValueError(f'Invalid {name} indices')
        self.n_features_in_ = matrix.shape[0]
        labels = self._labels(y_train,len(train))
        return self._rank(matrix,pool,train,labels)

    def _get_support_mask(self):
        check_is_fitted(self,'selected_indices_')
        mask = np.zeros(self.n_features_in_,dtype=bool)
        mask[self.selected_indices_] = True
        return mask
