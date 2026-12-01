"""Meaningful invariant checks for the single error-motivated repair."""
import unittest
import numpy as np
from frontier_repair import frontier
from lcmt_selector import select
class FrontierTests(unittest.TestCase):
    def test_minimal_C1_boundary_and_strict_mask(self):
        U=dict(labels=np.zeros(100,dtype=int),ids=np.array([str(i) for i in range(100)]),wf=np.arange(100,0,-1,dtype=float))
        rows=np.arange(40);ok=np.ones(100,bool);mask=frontier(U,rows,ok,.10)
        np.testing.assert_array_equal(np.flatnonzero(mask),np.arange(36,44))
        scores=np.arange(100,dtype=float)
        for method in ('REWEIGHT','STRATIFIED'):
            new,trace=select(U,rows,scores,ok,.10,method,exchange_mask=mask)
            changed=rows!=new
            self.assertLessEqual(changed.sum(),4)
            self.assertTrue(mask[rows[changed]].all() and mask[new[changed]].all())
            self.assertTrue(np.isin(np.arange(36),new).all())
    def test_default_exchange_mask_preserves_original_policy(self):
        U=dict(labels=np.repeat([0,1],50),ids=np.array([str(i) for i in range(100)]),wf=np.arange(100,dtype=float))
        rows=np.r_[np.arange(30),np.arange(50,80)];scores=np.arange(100,dtype=float);ok=np.ones(100,bool)
        for method in ('REWEIGHT','STRATIFIED'):
            a,_=select(U,rows,scores,ok,.1,method)
            b,_=select(U,rows,scores,ok,.1,method,exchange_mask=np.ones(100,bool))
            np.testing.assert_array_equal(a,b)
if __name__=='__main__':unittest.main()
