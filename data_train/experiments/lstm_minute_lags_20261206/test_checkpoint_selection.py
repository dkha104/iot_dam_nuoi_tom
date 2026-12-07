import unittest
from checkpoint_selection import strict_event_metrics

class Tests(unittest.TestCase):
    def test_zero_fpr_is_valid(self):
        self.assertTrue(strict_event_metrics({'recall':.85,'fpr':0.0}))
        self.assertTrue(strict_event_metrics({'recall':.8,'fpr':.1}))
    def test_missing_or_nonfinite_is_not_valid(self):
        for value in [None,float('nan'),float('inf')]:
            self.assertFalse(strict_event_metrics({'recall':.9,'fpr':value}))
            self.assertFalse(strict_event_metrics({'recall':value,'fpr':0.0}))
        self.assertFalse(strict_event_metrics({'recall':.79,'fpr':0}))

if __name__=='__main__':unittest.main()
