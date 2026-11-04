"""Evaluation metrics and training-only choice of the regularization parameter."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score, roc_auc_score



def metrics(y,pred,score):
    return {'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
            'accuracy':float(accuracy_score(y,pred)),
            'f1':float(f1_score(y,pred,zero_division=0)),
            'auroc':float(roc_auc_score(y,score))}


def choose_C(records,view):
    return min(records[view],key=lambda C:(-float(np.mean(records[view][C])),C))
