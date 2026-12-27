"""Group exact palette substitutions, keeping the V3 training boundary intact."""
from collections import Counter
import hashlib
import numpy as np


def pattern(image):
    # Code each visible RGBA value by order of first use, ignoring invisible RGB.
    # Skip flat fills and nearly unique palettes with little repeated structure.
    a=np.ascontiguousarray(image).copy()
    a[a[:,:,3]==0]=0
    keys={}
    labels=[keys.setdefault(v,len(keys)) for v in a.view('u4').ravel()]
    if len(keys)<2 or len(keys)>.8*len(labels):
        return None
    return hashlib.sha256(a[:,:,3].tobytes()+np.asarray(labels,dtype='<u2').tobytes()).digest()


def audit(parts):
    rows=[(s,n,x,y) for s in ('train','val','test') for n,x,y in parts[s]]
    parent=list(range(len(rows)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    seen={}
    inputs={}
    for i,(s,n,x,y) in enumerate(rows):
        for idx,a in enumerate((x,y)):
            key=pattern(a)
            if key is None:
                continue
            if idx==0:
                inputs[n]=key
            old=seen.setdefault((idx,key),i)
            parent[root(i)]=root(old)
    ids={n:root(i) for i,(_,n,_,_) in enumerate(rows)}
    counts=Counter(inputs.values())
    train_keys={inputs[n] for s,n,_,_ in rows if s=='train' and n in inputs}
    train_groups={ids[n] for s,n,_,_ in rows if s=='train'}
    val_groups={ids[n] for s,n,_,_ in rows if s=='val'}
    holdout={}
    for s,n,x,y in rows:
        if s=='train':
            holdout[n]='train'
        elif ids[n] in train_groups:
            holdout[n]='linked_train'
        elif s=='test' and ids[n] in val_groups:
            holdout[n]='linked_val'
        else:
            holdout[n]=s
    summary=dict(input_groups=sum(c>1 for c in counts.values()),input_members=sum(c for c in counts.values() if c>1),
                 test_inputs_linked_train=sum(inputs.get(n) in train_keys for s,n,_,_ in rows if s=='test'),
                 split={s:dict(Counter(holdout[n] for n,_,_ in parts[s])) for s in parts})
    return ids,holdout,summary


def is_neutral(a):
    return not np.any((np.ptp(a[:,:,:3],axis=2)>0)&(a[:,:,3]>0))


def compatible_pairs(rows):
    """Only use TRAIN pairs whose layouts AND target alpha are known to agree."""
    groups={}
    for i,(name,x,y) in enumerate(rows):
        key=pattern(x)
        if key is None or y[:,:,3].min()==255:
            continue
        groups.setdefault((key,y[:,:,3].tobytes()),[]).append(i)
    pairs=[]
    for members in groups.values():
        if len(members)>1:
            pairs.extend(zip(members,members[1:]+members[:1]))
    return list(pairs)
