import csv
import tempfile
import unittest
from pathlib import Path
from fuse_2d3d import tune,evaluate


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.rows=[]
        for split in ('val','test'):
            for i in range(6):
                for seed in (0,1):self.rows.append({'clip_name':f'{split}_{i}','split':split,'label':i%2,'seed':seed,'predicted_probability':.8 if i%2 else .2})
        self.a=self.write('a.csv',self.rows);self.b=self.write('b.csv',self.rows)

    def tearDown(self):self.temp.cleanup()

    def write(self,name,rows):
        p=self.root/name
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        return p

    def test_test_scores_cannot_change_selected_plan(self):
        before=tune(self.a,self.b,2)
        rows=[dict(r) for r in self.rows]
        for r in rows:
            if r['split']=='test':r['predicted_probability']='not even parsed';r['label']='ignored'
        changed=self.write('changed.csv',rows)
        self.assertEqual(before,tune(self.a,changed,2))

    def test_shuffle_does_not_break_alignment(self):
        b=self.write('shuffle.csv',list(reversed(self.rows)))
        plan=tune(self.a,b,2);report,rows=evaluate(plan,self.a,b)
        self.assertEqual(plan['weight_2d'],.5);self.assertEqual(report['results']['fusion']['pr_auc_ap'],1)
        self.assertEqual(len(rows),6)

    def test_missing_sample_rejected(self):
        b=self.write('missing.csv',self.rows[1:])
        with self.assertRaises(ValueError):tune(self.a,b,2)

    def test_duplicate_rejected(self):
        b=self.write('duplicate.csv',self.rows+[self.rows[0]])
        with self.assertRaises(ValueError):tune(self.a,b,2)

    def test_label_disagreement_rejected(self):
        rows=[dict(r) for r in self.rows];rows[0]['label']=1
        with self.assertRaises(ValueError):tune(self.a,self.write('wrong.csv',rows),2)

    def test_tampered_plan_rejected(self):
        plan=tune(self.a,self.b,2);plan['weight_2d']=.9
        with self.assertRaises(ValueError):evaluate(plan,self.a,self.b)

    def test_mean_rows_only(self):
        rows=[dict(r) for r in self.rows]
        means=[dict(r,seed='mean') for r in self.rows if r['seed']==0]
        for r in rows:r['predicted_probability']=1-float(r['predicted_probability'])
        path=self.write('means.csv',rows+means)
        plan=tune(path,path,seed_mode='mean')
        self.assertEqual(plan['seeds'],['mean'])
        self.assertEqual(evaluate(plan,path,path)[0]['results']['fusion']['pr_auc_ap'],1.)

    def test_val_changed_after_freeze_rejected(self):
        plan=tune(self.a,self.b,2)
        rows=[dict(r) for r in self.rows];rows[0]['predicted_probability']=.3
        with self.assertRaises(ValueError):evaluate(plan,self.write('val_changed.csv',rows),self.b)

    def test_val_test_overlap_rejected(self):
        rows=[dict(r) for r in self.rows]
        for r in rows:
            if r['split']=='test':r['clip_name']=r['clip_name'].replace('test','val')
        a=self.write('overlap.csv',rows);plan=tune(a,a,2)
        with self.assertRaises(ValueError):evaluate(plan,a,a)


if __name__=='__main__':unittest.main()
