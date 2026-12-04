"""Analytical, bounded tests for sample-based evaluation and paired noise."""
import unittest
import numpy as np
import torch
from evaluation.posttrain_metrics import kde_nll,energy,scores,constant_velocity,clustered_difference
from scripts.posttrain_sample import paired_sample
from scripts.posttrain_audit import counterfactual,physical_point_keys,future_heading_change


class ScoresTests(unittest.TestCase):
    def test_exact_gaussian_kernel_and_stability(self):
        p=np.zeros((2,3,2));y=np.zeros((3,2))
        self.assertAlmostEqual(kde_nll(p,y,2),np.log(2*np.pi*4))
        self.assertTrue(np.isfinite(kde_nll(p,y+1e8,.1)))
        self.assertAlmostEqual(energy(p,y),0)

    def test_energy_diversity_and_whole_path_minima(self):
        p=np.zeros((2,2,3));p[0,0,2]=2;p[1,1,2]=2
        y=np.zeros((2,3));r=scores(p,y)
        self.assertEqual(r['verticalMinADE'],1)
        self.assertEqual(r['verticalMinFDE'],0)
        self.assertAlmostEqual(energy(p[...,2:],y[...,2:]),np.sqrt(2)-.5)
        self.assertEqual(r['verticalDiversity'],2)
        self.assertEqual(scores(np.zeros_like(p),y)['horizontalCoverage90'],1)

    def test_velocity_and_cluster(self):
        obs=np.array([[1,2,3,4,5,6]])
        np.testing.assert_equal(constant_velocity(obs,[4,8]),[[17,22,27],[33,42,51]])
        r=clustered_difference([2,2,2],[1,1,1],['a','a','b'],n_boot=50)
        self.assertEqual(r['ci_low'],1);self.assertEqual(r['aircraft'],2)

    def test_cluster_interval_does_not_shrink_from_duplicate_windows(self):
        original=clustered_difference([0,10],[0,0],['a','b'])
        replicated=clustered_difference(np.repeat([0,10],20),np.zeros(40),np.repeat(['a','b'],20))
        self.assertEqual(original['ci_low'],replicated['ci_low'])
        self.assertEqual(original['ci_high'],replicated['ci_high'])
        self.assertEqual(replicated['ci_low'],0);self.assertEqual(replicated['ci_high'],10)

    def test_physical_unit_scaling(self):
        p=np.arange(24,dtype=float).reshape(3,4,2);y=np.zeros((4,2))
        self.assertAlmostEqual(energy(p*1000,y*1000),energy(p,y)*1000)
        self.assertAlmostEqual(kde_nll(p*1000,y*1000,2000)-kde_nll(p,y,2),2*np.log(1000))

    def test_noise_pairing_and_prefix(self):
        class Velocity(torch.nn.Module):
            def forward(self,obs,x,t,trel,**kw):return torch.zeros_like(x)
        model=Velocity();obs=torch.zeros(1,43,6);t=torch.zeros(1,86)
        a=paired_sample(model,obs,t,None,7,42,20,2,chunk=20)
        b=paired_sample(model,obs,t,torch.ones(1,256),7,42,40,2,chunk=20)
        np.testing.assert_array_equal(a,b[:20])

    def test_literal_atc_numeric_edits(self):
        self.assertEqual(counterfactual('delta fly heading two seven zero')[1],
                         'delta fly heading three zero zero')
        self.assertEqual(counterfactual('climb and maintain four thousand')[2:],(4000,5000))
        self.assertEqual(counterfactual('descend and maintain six thousand')[2:],(6000,5000))
        self.assertEqual(counterfactual('maintain two one zero knots')[2:],(210,230))
        self.assertEqual(counterfactual('climb maintain one one thousand')[2:],(11000,12000))
        self.assertEqual(counterfactual('descend to six thousand five hundred')[2:],(6500,5500))
        self.assertIsNone(counterfactual('delta two seven zero contact tower'))

    def test_absolute_point_alias_screen(self):
        trajectory=np.zeros((2,3,6));trajectory[...,2]=1000
        origins=np.array([[37.,-122.],[37.001,-122.]])
        trajectory[1,:,1]=-6371000*np.deg2rad(.001)
        times=np.tile(np.arange(3)*4,(2,1))
        keys=physical_point_keys(trajectory,times,origins)
        np.testing.assert_array_equal(keys[0],keys[1])
        shifted=times.copy();shifted[1]+=100
        keys=physical_point_keys(trajectory,shifted,origins)
        self.assertEqual(len(np.intersect1d(keys[0],keys[1])),0)

    def test_heading_changes_across_north_are_continuous(self):
        states=np.zeros((2,86,6));course=np.zeros((2,86))
        course[0,:43]=359;course[0,43:]=np.linspace(1,20,43)
        course[1,:43]=1;course[1,43:]=np.linspace(359,340,43)
        states[...,3]=np.sin(np.deg2rad(course));states[...,4]=np.cos(np.deg2rad(course))
        np.testing.assert_allclose(future_heading_change(states),[21,-21])


if __name__=='__main__':unittest.main()
