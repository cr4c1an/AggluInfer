"""Small coefficient checks; no weights are loaded or converted."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import numpy as np
from prepare_compact import encode_half

class CoefficientTest(unittest.TestCase):
    def test_scale_reconstruction(self):
        values=np.array([0,0.125,0.5,1],dtype='f4')
        codes,base,recovered=encode_half(values,4,8,False)
        self.assertEqual(codes.dtype,np.dtype('u1'))
        np.testing.assert_array_equal(recovered,values)

    def test_signed_offsets_and_zero(self):
        values=np.array([-1,-0.5,0,0.5,1],dtype='f4')
        codes,base,recovered=encode_half(values,3,7,True)
        np.testing.assert_array_equal(recovered,values)
        self.assertEqual(int(codes[2]),0)

    def test_rounding_is_explicit(self):
        values=np.array([0.13,0.37,0.79],dtype='f4')
        codes,base,recovered=encode_half(values,4,8,False)
        self.assertTrue(np.isfinite(recovered).all())
        self.assertGreater(float(np.max(np.abs(values-recovered))),0)
        self.assertLess(float(np.max(np.abs(values-recovered))),0.04)

if __name__=='__main__':unittest.main()
