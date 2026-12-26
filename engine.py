import math, random, statistics, hashlib, json, sqlite3, tempfile, pathlib, collections, time, heapq, re, itertools, hmac
from statistics import mean, median

def result(metrics, chart, points, columns, rows, note):
    return dict(metrics=metrics, chart=chart, points=points, columns=columns, rows=rows, note=note)
def pct(x): return f'{100*x:.1f}%'
def f(x): return f'{x:.3f}'
def mae(a,b): return mean(abs(x-y) for x,y in zip(a,b))
def accuracy(a,b): return mean(x==y for x,y in zip(a,b))
def sigmoid(x): return 1/(1+math.exp(-max(-30,min(30,x))))
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def percentile(a,q): return sorted(a)[min(len(a)-1,max(0,math.ceil(q*len(a))-1))]

def run(s):
    r=random.Random(150);n=48; edges=[(i,(i+1)%n) for i in range(n)]+[(r.randrange(n),r.randrange(n)) for _ in range(65)];bad={4,9,15,31,38};x=[r.uniform(.05,.35)+(.65 if i in bad else 0) for i in range(n)];adj=[[] for _ in x]
    for a,b in edges:
        if a!=b:adj[a].append(b);adj[b].append(a)
    for i in range(n):
        if not adj[i]:adj[i]=[i]
    score=[.72*x[i]+.28*mean(x[j] for j in adj[i]) for i in range(n)]; threshold=.37+.04*s;pred={i for i,v in enumerate(score) if v>=threshold};tp=len(bad&pred);precision=tp/max(1,len(pred));recall=tp/len(bad);rows=[(i,len(adj[i]),round(x[i],3),round(score[i],3),'Flag' if i in pred else 'Pass','Fraud' if i in bad else 'Normal') for i in sorted(range(n),key=lambda i:score[i],reverse=True)]
    assert len(score)==n and all(0<=v<=1 for v in score)
    return result([('Graph nodes',str(n),'Synthetic transaction accounts'),('Flagged',str(len(pred)),f'Threshold {threshold:.2f}'),('Precision',pct(precision),'Known synthetic labels'),('Recall',pct(recall),'Known synthetic labels')],('Node features vs message-passing score','Local feature','Neighbor aggregate'),[(str(i),x[i],score[i]) for i in range(20)],['Node','Degree','Local','Graph score','Flag','Label'],rows,'One fixed-weight graph message-passing layer, not a trained GNN or PyTorch Geometric model.')
