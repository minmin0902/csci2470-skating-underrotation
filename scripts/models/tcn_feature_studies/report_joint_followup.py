"""Audit and report grouped reassessment and the separate13+angles trial."""
import csv,json,os
os.environ.setdefault('MPLCONFIGDIR','/tmp/skating-tcn-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from run_screen import ROOT,plus,tcn,prepare,sha,write,scores
from common import best_threshold
from joint_inputs import JointTCN
from j13_angles import Joint13Angles
from group_cv import BASE,signature,source_hashes,predict


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def main():
    torch.set_num_threads(2);root=ROOT/'joint_followup';out=root/'report';out.mkdir(exist_ok=True)
    plan=json.loads((BASE/'plan.json').read_text());copy=dict(plan);pid=copy.pop('plan_id');assert signature(copy)==pid
    assert source_hashes()==plan['source_hashes'] and sha(BASE/'development_arrays.npz')==plan['array_sha256']
    data=np.load(BASE/'development_arrays.npz');X,M,y=data['X'],data['M'],data['y']
    fold_rows=[];run_rows=[];prediction_rows=[];selection_checks=0
    for f in plan['folds']:
        fold=f['fold'];ix=f['indices'];names=[plan['rows'][i]['name'] for i in ix['outer_assessment']]
        labels=y[ix['outer_assessment']];inner=tuple(v[ix['inner_stop']] for v in (X,M,y))
        train_y=y[ix['train']];lossf=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1-train_y.mean())/train_y.mean(),device=tcn.DEV))
        fold_stats={}
        for mode in ('j17','j13'):
            outer_probs=[];inner_probs=[];seed_aps=[]
            for seed in (0,1):
                folder=BASE/f'fold{fold}'/f'{mode}_seed{seed}'
                result=json.loads((folder/'result.json').read_text());selected=json.loads((folder/'selection.json').read_text())
                assert result['runtime']['plan_id']==pid and not result['outer_used_for_selection'] and not result['test_evaluated']
                assert sha(folder/'best.pt')==result['checkpoint_sha256']==selected['checkpoint_sha256']
                assert sha(folder/'assessment.csv')==result['prediction_sha256']
                raw=read(folder/'assessment.csv');by={r['name']:r for r in raw}
                assert len(by)==len(raw)==len(names) and set(by)==set(names)
                assert all(r['role']=='outer_assessment' and int(r['fold'])==fold and int(r['seed'])==seed and r['mode']==mode for r in raw)
                np.testing.assert_array_equal([int(by[n]['under']) for n in names],labels)
                p=np.array([float(by[n]['prob']) for n in names]);met=scores(labels,p,selected['threshold'])
                assert all(abs(float(v)-result['assessment_metrics'][k])<1e-12 for k,v in met.items())
                model=JointTCN(mode).to(tcn.DEV);model.load_state_dict(torch.load(folder/'best.pt',map_location=tcn.DEV,weights_only=True))
                pi,ap,_=predict(model,inner,lossf)
                assert abs(ap-selected['best_inner_ap'])<1e-12
                assert abs(best_threshold(inner[2],pi)-selected['threshold'])<1e-7
                selection_checks+=1;outer_probs.append(p);inner_probs.append(pi);seed_aps.append(float(met['pr_auc']))
                run_rows.append(dict(fold=fold,mode=mode,seed=seed,outer_ap=float(met['pr_auc']),inner_ap=ap,
                                     epochs=selected['epochs'],best_epoch=selected['best_epoch']))
                prediction_rows.extend(raw)
            meanp=np.mean(outer_probs,0);threshold=best_threshold(inner[2],np.mean(inner_probs,0))
            fold_stats[mode]=dict(ensemble={k:float(v) for k,v in scores(labels,meanp,threshold).items()},
                                  seed_mean_ap=float(np.mean(seed_aps)),seed_std_ddof0=float(np.std(seed_aps)),
                                  threshold_from_inner_ensemble=threshold,seed_aps=seed_aps)
            for n,index,yy,pp in zip(names,ix['outer_assessment'],labels,meanp):
                prediction_rows.append(dict(name=n,program=plan['rows'][index]['sample'],fold=fold,role='outer_assessment',under=int(yy),mode=mode,seed='mean2',prob=float(pp)))
        fold_rows.append(dict(fold=fold,counts=f['counts'],models=fold_stats,
                              paired_ensemble_ap_gain=fold_stats['j13']['ensemble']['pr_auc']-fold_stats['j17']['ensemble']['pr_auc'],
                              paired_seed_mean_ap_gain=fold_stats['j13']['seed_mean_ap']-fold_stats['j17']['seed_mean_ap']))
    macro={mode:dict(mean_fold_ensemble_ap=float(np.mean([f['models'][mode]['ensemble']['pr_auc'] for f in fold_rows])),
                    std_across_folds_ddof0=float(np.std([f['models'][mode]['ensemble']['pr_auc'] for f in fold_rows])),
                    mean_fold_seed_mean_ap=float(np.mean([f['models'][mode]['seed_mean_ap'] for f in fold_rows]))) for mode in ('j17','j13')}
    # Separate angles experiment: original development split only.
    _,val,_=prepare();vx,vm,vz,vy=plus.build(val,['joints3d_sam3db.npz'],['coco3d'],{});vz=vz[:,:0];vnames=[r['name'] for r in val]
    decision=json.loads((root/'angles_decision.json').read_text());expected=range(5) if decision['extend'] else range(2)
    angles_probs=[];reference_probs=[];angle_runs=[]
    for seed in expected:
        folder=root/('angles_pilot' if seed<2 else 'angles_extension')
        state=json.loads((folder/'progress.json').read_text());assert state['status']=='complete'
        run=next(r for r in state['runs'] if r['seed']==seed);assert run['checkpoint_predictions_verified'] and not run['test_evaluated']
        manifest=json.loads((folder/'manifest.json').read_text());assert all(sha(ROOT/n)==h for n,h in manifest['source_hashes'].items())
        by={r['name']:r for r in read(folder/f'val_seed{seed}.csv')};assert set(by)==set(vnames)
        p=np.array([float(by[n]['prob']) for n in vnames]);np.testing.assert_array_equal([int(by[n]['under']) for n in vnames],vy)
        model=Joint13Angles().to(tcn.DEV);model.load_state_dict(torch.load(folder/f'seed{seed}.pt',map_location=tcn.DEV,weights_only=True))
        np.testing.assert_allclose(plus.predict(model,vx,vm,vz),p,atol=1e-6,rtol=1e-6)
        ref=ROOT/'joint_ablation'/('j13_pilot' if seed<2 else 'j13_extension' if seed<4 else 'j13_extension_seed4')
        b={r['name']:r for r in read(ref/f'val_seed{seed}.csv')};pr=np.array([float(b[n]['prob']) for n in vnames])
        ref_model=JointTCN('j13').to(tcn.DEV);ref_model.load_state_dict(torch.load(ref/f'seed{seed}.pt',map_location=tcn.DEV,weights_only=True))
        np.testing.assert_allclose(plus.predict(ref_model,vx,vm,vz),pr,atol=1e-6,rtol=1e-6)
        av=float(scores(vy,p,.5)['pr_auc']);rv=float(scores(vy,pr,.5)['pr_auc']);assert abs(av-run['val_ap'])<1e-12
        angles_probs.append(p);reference_probs.append(pr);angle_runs.append(dict(seed=seed,j13_ap=rv,j13_angles_ap=av,gain=av-rv))
    angles_summary=dict(seeds=list(expected),runs=angle_runs,
        j13_mean_ap=float(np.mean([r['j13_ap'] for r in angle_runs])),angles_mean_ap=float(np.mean([r['j13_angles_ap'] for r in angle_runs])),
        j13_ensemble_ap=float(scores(vy,np.mean(reference_probs,0),.5)['pr_auc']),angles_ensemble_ap=float(scores(vy,np.mean(angles_probs,0),.5)['pr_auc']),decision=decision)
    results=dict(schema='joint-followup-v1',grouped_stability=dict(folds=fold_rows,macro_summary=macro,
                   j13_ensemble_winning_folds=sum(f['paired_ensemble_ap_gain']>0 for f in fold_rows),inner_checkpoint_rechecks=selection_checks,
                   assessment_clips=len(plan['rows']),original_test_excluded=True),angles_original_split=angles_summary,
                 test_evaluated=False,fusion_rerun=False,ctrgcn_changed=False,
                 limitations=['Feature hypotheses previously selected using original development data; not a completely new blind holdout.',
                              'Outer folds have overlapping training data; fold/seed differences are descriptive, not independent significance replicates.',
                              'Each outer ensemble averages2models, unlike the previous5model ensemble; compare17/13 within identical folds only.',
                              'CV uses fewer training clips and different early-stop samples than the original split; absolute AP differences are not attributable solely to assessment-video composition.',
                              'Angles choice uses the old development split only; no outer-fold feedback controls its settings.'])
    write(out/'results.json',results)
    with (out/'assessment_predictions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['name','program','fold','role','under','mode','seed','prob']);w.writeheader();w.writerows(prediction_rows)
    with (out/'assessment_runs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=run_rows[0]);w.writeheader();w.writerows(run_rows)
    with (out/'angles_runs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=angle_runs[0]);w.writeheader();w.writerows(angle_runs)
    fig,ax=plt.subplots(figsize=(8,4.5),constrained_layout=True);x=np.arange(3)
    ax.bar(x-.18,[f['models']['j17']['ensemble']['pr_auc'] for f in fold_rows],width=.36,label='17 joints')
    ax.bar(x+.18,[f['models']['j13']['ensemble']['pr_auc'] for f in fold_rows],width=.36,label='13 joints')
    ax.set(xticks=x,xticklabels=['Fold0','Fold1','Fold2'],ylabel='Outer assessment AP',title='Program-grouped reassessment (2-model ensembles)',ylim=(0,1));ax.legend();ax.grid(axis='y',alpha=.2)
    fig.savefig(out/'grouped_ap.png',dpi=160);fig.savefig(out/'grouped_ap.pdf');plt.close(fig)
    table=''.join(f'<tr><td>{f["fold"]}</td><td>{f["counts"]["outer_assessment"]["clips"]}</td><td>{f["models"]["j17"]["ensemble"]["pr_auc"]:.4f}</td><td>{f["models"]["j13"]["ensemble"]["pr_auc"]:.4f}</td><td>{f["paired_ensemble_ap_gain"]:+.4f}</td></tr>' for f in fold_rows)
    table+=f'<tr><td>三折宏平均</td><td>—</td><td>{macro["j17"]["mean_fold_ensemble_ap"]:.4f}</td><td>{macro["j13"]["mean_fold_ensemble_ap"]:.4f}</td><td>{macro["j13"]["mean_fold_ensemble_ap"]-macro["j17"]["mean_fold_ensemble_ap"]:+.4f}</td></tr>'
    angle_table=''.join(f'<tr><td>{r["seed"]}</td><td>{r["j13_ap"]:.4f}</td><td>{r["j13_angles_ap"]:.4f}</td><td>{r["gain"]:+.4f}</td></tr>' for r in angle_runs)
    (out/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>13点稳定性与angles试验</title><style>body{font:18px/1.7 system-ui;max-width:1050px;margin:35px auto;padding:0 20px;color:#173440}table{border-collapse:collapse;width:100%}td,th{padding:11px;border:1px solid #cad7df;text-align:left}img{max-width:100%}.note{padding:15px;background:#fff0da}</style><h1>13点：节目分组稳定性与angles对照</h1><p class="note">本轮完全不评估原test，不做融合，不修改CTR-GCN。两项实验分别报告，不能将不同划分的AP当作同一次排名。</p><h2>1. 原train＋val内的三折节目分组评价</h2><p>每折先留出约三分之一节目做外层评价；剩余节目中再留10%做早停和阈值选择。每个模型训练seeds0/1。只有选好内层权重、保存阈值后，才对外层片段推理。外层没有用于调参或选epoch。</p><table><tr><th>折</th><th>外层片段数</th><th>17点 ensemble AP</th><th>13点 ensemble AP</th><th>差值</th></tr>'''+table+'</table><img src="grouped_ap.png" alt="Program grouped outer assessment AP"><p>每折ensemble只有两个模型；不能直接与原固定val上的五模型0.640比较。三折训练集彼此重叠，不输出独立重复的显著性结论。此前已用开发集选择13点假设，因此这仍不是全新盲测。</p><h2>2. 原开发划分：13点＋angles</h2><table><tr><th>Seed</th><th>13点 AP</th><th>13点＋angles AP</th><th>差值</th></tr>'+angle_table+'</table>'+f'<p>单模型平均AP {angles_summary["j13_mean_ap"]:.4f} → {angles_summary["angles_mean_ap"]:.4f}；对应ensemble AP {angles_summary["j13_ensemble_ap"]:.4f} → {angles_summary["angles_ensemble_ap"]:.4f}。'+('达到原先门槛，已补齐五seed。' if decision['extend'] else '未达到原先门槛，停在两seed小试。')+'</p><p>原来的13点39维坐标加上10维肩/髋方向特征；眼耳没有重新加入。Angles在原17点坐标中计算，但只读取保留的肩和髋。Meta、vel和新增强保持关闭。</p><p><a href="results.json">完整结果</a> · <a href="assessment_runs.csv">外层逐次成绩</a> · <a href="assessment_predictions.csv">外层预测（不可当普通val/test融合CSV）</a> · <a href="angles_runs.csv">Angles逐seed对照</a> · <a href="grouped_ap.pdf">外层曲线PDF</a></p></html>')
    print(json.dumps(dict(cv_macro=macro,cv_j13_winning_folds=results['grouped_stability']['j13_ensemble_winning_folds'],angles=angles_summary,test_evaluated=False),indent=2))


if __name__=='__main__':main()
