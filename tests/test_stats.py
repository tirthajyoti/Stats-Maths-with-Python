from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
import R_Functions as rf
ROOT=Path(__file__).resolve().parents[1]

def test_probability_functions():
    assert rf.pnorm(0) == pytest.approx(.5)
    assert rf.qnorm(.5) == pytest.approx(0)
    assert rf.dbinom(2,4,.5) == pytest.approx(.375)
    assert rf.mean([1,2,3]) == pytest.approx(2)

def test_demo_data():
    from scripts.demo_datasets import concrete_data, bmi_data
    d=concrete_data()
    assert d.shape==(300,9)
    assert np.isfinite(d.to_numpy()).all()
    bmi=bmi_data()
    assert len(bmi)==600
    assert set(bmi.RIAGENDR)=={1,2}

def test_monte_carlo():
    nb=json.loads((ROOT/'Monte-Carlo-integration.ipynb').read_text())
    n={'np':np}
    for i in [6,18,20]:exec(''.join(nb['cells'][i]['source']),n)
    np.random.seed(42)
    from scipy.integrate import quad
    expected=quad(n['f1'],0,4)[0]
    assert n['monte_carlo_uniform'](n['f1'],0,4,10000)==pytest.approx(expected,rel=.01)

def test_lp():
    n={}
    nb=json.loads((ROOT/'Packt-Maths-Data-Scientist/Shirt_manufacturing_optimization_using_PuLP.ipynb').read_text())
    for c in nb['cells']:
        if c['cell_type']=='code':exec(''.join(c['source']),n)
    assert n['c'].varValue==100
    assert n['s'].varValue==170

def test_inventory():
    assert len(list(ROOT.rglob('*.ipynb')))>=32
