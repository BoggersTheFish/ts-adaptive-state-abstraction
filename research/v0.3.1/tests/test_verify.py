import unittest
from audit031 import verify

class VerifyTests(unittest.TestCase):
    def test_parent_path_not_accepted_in_evidence_inventory(self):
        with self.assertRaises(ValueError):verify.safe_path(verify.ROOT,'../private')

    def test_all_inherited_inventoried_bytes_are_unchanged(self):
        self.assertEqual(verify.inherited_failures(),[])

if __name__=='__main__':unittest.main()
