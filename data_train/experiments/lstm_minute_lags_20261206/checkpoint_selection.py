"""Treat a measured FPR of zero as a valid result; undefined metrics fail."""
import math

def strict_event_metrics(metrics,recall_min=.8,fpr_max=.1):
    recall,fpr=metrics.get('recall'),metrics.get('fpr')
    return bool(recall is not None and fpr is not None and math.isfinite(recall)
                and math.isfinite(fpr) and recall_min<=recall<=1 and 0<=fpr<=fpr_max)
