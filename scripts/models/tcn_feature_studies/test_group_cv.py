import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from group_cv import split_plan,fit_inner,CONFIG


class CVTests(unittest.TestCase):
    def test_group_separation_and_complete_outer_coverage(self):
        rows=[dict(name=f'p{g}_e{i}',sample=g,label='<' if i%2 else 'ok') for g in range(60) for i in range(2)]
        plan=split_plan(rows);self.assertEqual(plan,split_plan(rows))
        self.assertEqual(sorted(i for f in plan['folds'] for i in f['indices']['outer_assessment']),list(range(120)))
        for f in plan['folds']:
            groups=[{rows[i]['sample'] for i in f['indices'][part]} for part in ('train','inner_stop','outer_assessment')]
            self.assertTrue(all(not groups[i]&groups[j] for i,j in ((0,1),(0,2),(1,2))))

    def test_inner_training_saves_selection_without_outer_data(self):
        rng=np.random.default_rng(17)
        def array(n):return rng.normal(size=(n,16,51)).astype('float32'),np.ones((n,16),'float32'),(np.arange(n)%2).astype('float32')
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            _,_,selected=fit_inner('j13',0,array(8),array(4),folder,dict(CONFIG,epochs=2,patience=2,batch=4))
            self.assertTrue((folder/'selection.json').is_file());self.assertFalse((folder/'assessment.csv').exists())
            self.assertTrue(selected['checkpoint_predictions_verified'])


if __name__=='__main__':torch.set_num_threads(2);unittest.main()
