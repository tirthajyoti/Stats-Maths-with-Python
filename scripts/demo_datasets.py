"""Offline synthetic fixtures for educational statistical examples, not real records."""
from pathlib import Path
import numpy as np
import pandas as pd

def concrete_data():
    rng=np.random.default_rng(42)
    names=['Cement (component 1)(kg in a m^3 mixture)',
           'Blast Furnace Slag (component 2)(kg in a m^3 mixture)',
           'Fly Ash (component 3)(kg in a m^3 mixture)',
           'Water  (component 4)(kg in a m^3 mixture)',
           'Superplasticizer (component 5)(kg in a m^3 mixture)',
           'Coarse Aggregate  (component 6)(kg in a m^3 mixture)',
           'Fine Aggregate (component 7)(kg in a m^3 mixture)', 'Age (day)']
    x=rng.uniform(1,100,(300,8))
    d=pd.DataFrame(x,columns=names)
    d['Concrete compressive strength(MPa, megapascals) ']=3+x@np.array([.22,.04,.08,-.12,.03,.01,.02,.15])+rng.normal(0,3,len(x))
    return d

def thyroid_data(names):
    rng=np.random.default_rng(43)
    size=400
    d=pd.DataFrame(index=range(size),columns=names)
    for col in names:
        d[col]=rng.choice(['f','t'],size)
    d['sex']=rng.choice(['F','M'],size)
    d['age']=rng.integers(18,80,size)
    for col in ('TSH','T3','TT4','T4U','FTI','TBG'):
        d[col]=rng.uniform(.5,5,size)
    # Fictional labels only; this is not a model of thyroid disease.
    prob=1/(1+np.exp(-(-1 + .35*d['TSH'] + .02*(d['age']-45))))
    d['response']=np.where(rng.random(size)<prob,'hypothyroid','negative')
    return d

def bmi_data():
    rng=np.random.default_rng(44)
    groups=rng.integers(1,3,600)
    # Invented values for the two-sample test, not measurements.
    return pd.DataFrame({'RIAGENDR':groups,'BMXBMI':rng.normal(25+2*(groups==2),4,600)})

def load_or_demo(path, demo, **kwargs):
    p=Path(path)
    if p.is_file():
        print(f"Using user-supplied local teaching dataset: {p}")
        return pd.read_csv(p,**kwargs)
    print("SYNTHETIC DEMONSTRATION DATA — not actual observations; numerical results are illustrative.")
    return demo()
