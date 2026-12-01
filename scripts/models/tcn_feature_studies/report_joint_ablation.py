"""Verify saved weights and export matched-seed joint-input comparisons."""
import csv
import json
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/skating-tcn-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from run_screen import ROOT,plus,tcn,prepare,scores,sha,write
from joint_inputs import JointTCN
from joint_decision import choose


def load_csv(path,names,y):
    with path.open() as f:rows=list(csv.DictReader(f))
    key='name' if 'name' in rows[0] else 'clip_name'
    by={r[key]:r for r in rows};assert len(by)==len(rows)==len(names) and set(by)==set(names)
    np.testing.assert_array_equal([int(by[n].get('under',by[n]['label'])) for n in names],y)
    assert all(r['split']=='val' for r in rows)
    return np.array([float(by[n].get('prob',by[n].get('predicted_probability'))) for n in names])


def main():
    torch.set_num_threads(2);root=ROOT/'joint_ablation'
    anchor=json.loads((ROOT/'screen_seed0/manifest.json').read_text())
    old=json.loads((ROOT/'confirm5/report/results.json').read_text())
    _,val,_=prepare();X,M,Z,y=plus.build(val,['joints3d_sam3db.npz'],['coco3d'],{});Z=Z[:,:0]
    names=[r['name'] for r in val];ap=lambda p:float(scores(y,p,.5)['pr_auc'])
    predictions={};rows=[];curves=[]
    for mode in ('j13','j13_bones'):
        folders=[root/(mode+'_pilot')]
        folders.extend(sorted(p for p in root.glob(mode+'_extension*') if p.is_dir()))
        for folder in folders:
            manifest=json.loads((folder/'manifest.json').read_text());state=json.loads((folder/'progress.json').read_text())
            assert state['status']=='complete' and not manifest['test_scores_computed']
            for field in ('upstream_hashes','data_hashes','split_ids','device','torch'):assert manifest[field]==anchor[field],field
            assert all(sha(ROOT/n)==h for n,h in manifest['local_source_hashes'].items())
            assert manifest['config']==json.loads((ROOT/'confirm5/reused_seed0/baseline/summary.json').read_text())['config']
            for r in state['runs']:
                seed=r['seed'];key=(mode,seed);assert key not in predictions
                p=load_csv(folder/f'val_seed{seed}.csv',names,y)
                model=JointTCN(mode).to(tcn.DEV)
                model.load_state_dict(torch.load(folder/f'seed{seed}.pt',map_location=tcn.DEV,weights_only=True))
                np.testing.assert_allclose(plus.predict(model,X,M,Z),p,atol=1e-6,rtol=1e-6)
                assert abs(ap(p)-r['val_ap'])<1e-12
                predictions[key]=p
                rows.append(dict(mode=mode,seed=seed,val_ap=ap(p),epochs=r['epochs'],parameters=r['parameters'],
                                 checkpoint_predictions_verified=True,checkpoint_sha256=sha(folder/f'seed{seed}.pt')))
                c=json.loads((folder/f'validation_calls_seed{seed}.json').read_text())[:r['epochs']]
                assert len(c)==r['epochs'];curves.append((mode,seed,c))
    for s in range(5):
        r=next(r for r in old['sources'] if r['setting']=='baseline' and r['seed']==s)
        folder=ROOT/r['source_folder'];file=folder/f'val_seed{s}.csv'
        assert sha(file)==r['prediction_sha256'] and sha(folder/f'seed{s}.pt')==r['checkpoint_sha256']
        p=load_csv(file,names,y);model=JointTCN('j17').to(tcn.DEV)
        model.load_state_dict(torch.load(folder/f'seed{s}.pt',map_location=tcn.DEV,weights_only=True))
        np.testing.assert_allclose(plus.predict(model,X,M,Z),p,atol=1e-6,rtol=1e-6)
        predictions[('j17',s)]=p
    decision=choose([ap(predictions[('j17',s)]) for s in (0,1)],
                    {mode:[ap(predictions[(mode,s)]) for s in (0,1)] for mode in ('j13','j13_bones')})
    selected=decision['selected_extension']
    for mode in ('j13','j13_bones'):
        actual=sorted(s for m,s in predictions if m==mode)
        assert actual==(list(range(5)) if selected==mode else [0,1]),'Complete selected extension first'
    def stats(mode,seeds):
        pp=np.stack([predictions[(mode,s)] for s in seeds]);aa=np.array([ap(p) for p in pp])
        return dict(seeds=seeds,aps=aa.tolist(),mean_ap=float(aa.mean()),std_ddof0=float(aa.std()),ensemble_ap=ap(pp.mean(0)))
    pilot={mode:stats(mode,[0,1]) for mode in ('j17','j13','j13_bones')}
    confirmation={mode:stats(mode,list(range(5))) for mode in ('j17',selected)} if selected else None
    paired=[ap(predictions[(selected,s)])-ap(predictions[('j17',s)]) for s in range(5)] if selected else None
    result=dict(schema='3d-joint-input-ablation-v1',pilot=pilot,decision=decision,confirmation=confirmation,
                val_clips=len(val),val_positives=int(y.sum()),runs=rows,
                bone_added_pilot_pairwise_gains=[ap(predictions[('j13_bones',s)])-ap(predictions[('j13',s)]) for s in (0,1)],
                selected_five_seed_paired_gains=paired,
                new_seeds_2_to_4_mean_gain=float(np.mean(paired[2:])) if paired else None,
                parameter_counts={m:sum(p.numel() for p in JointTCN(m).parameters()) for m in ('j17','j13','j13_bones')},
                test_evaluated=False,fusion_rerun=False,
                limitations=['Fixed validation split reused for multiple exploratory choices; not independent evidence of generalization.',
                             'Input dimension changes first-layer parameter count.',
                             'Bone vectors are deterministic geometry, not new information.',
                             'Only best qualifying candidate extended; other hypotheses remain two-seed pilots.'])
    out=root/'report';out.mkdir(exist_ok=True);write(out/'results.json',result)
    with (out/'pilot_per_seed.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['mode','seed','val_ap','delta_vs_j17']);w.writeheader()
        for mode in ('j17','j13','j13_bones'):
            for s in (0,1):w.writerow(dict(mode=mode,seed=s,val_ap=ap(predictions[(mode,s)]),delta_vs_j17=ap(predictions[(mode,s)])-ap(predictions[('j17',s)])))
    with (out/'val_predictions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['name','split','under','mode','seed','prob']);w.writeheader()
        for (mode,s),p in sorted(predictions.items()):
            for i,n in enumerate(names):w.writerow(dict(name=n,split='val',under=int(y[i]),mode=mode,seed=s,prob=float(p[i])))
    fig,axes=plt.subplots((len(curves)+1)//2,2,figsize=(11,3.1*((len(curves)+1)//2)),squeeze=False,constrained_layout=True)
    for ax,(mode,s,curve) in zip(axes.flat,curves):
        ax.plot(range(1,len(curve)+1),[r['val_ap'] for r in curve],label='Validation AP')
        ax.axhline(ap(predictions[('j17',s)]),linestyle='--',color='#986a9d',label='17-joint selected val AP')
        ax.set(title=f'{mode}, seed{s}',xlabel='Epoch',ylabel='AP',ylim=(0,1));ax.grid(alpha=.2);ax.legend(fontsize=8)
    for ax in list(axes.flat)[len(curves):]:ax.set_visible(False)
    fig.savefig(out/'val_curves.png',dpi=150);fig.savefig(out/'val_curves.pdf');plt.close(fig)
    table=''.join(f'<tr><td>{mode}</td><td>{r["aps"][0]:.4f}</td><td>{r["aps"][1]:.4f}</td><td>{r["mean_ap"]:.4f}</td><td>{r["ensemble_ap"]:.4f}</td></tr>' for mode,r in pilot.items())
    extra=''
    if confirmation:
        extra='<h2>五seed扩展</h2><table><tr><th>输入</th><th>单模型平均±标准差</th><th>五模型ensemble AP</th></tr>'+''.join(f'<tr><td>{m}</td><td>{r["mean_ap"]:.4f} ± {r["std_ddof0"]:.4f}</td><td>{r["ensemble_ap"]:.4f}</td></tr>' for m,r in confirmation.items())+'</table>'
        extra+=f'<p>配对差值为{[round(v,4) for v in paired]}，{sum(v>0 for v in paired)}/5次更高。新增seeds2–4平均差为{np.mean(paired[2:]):+.4f}，没有延续初筛两seed的平均增益。单模型优势并不稳定；ensemble的val增益仍需要独立评估。标准差ddof=0。</p>'
    note=f'按预设门槛，扩展{selected}到五个seed。' if selected else '两个方案均未达到预设扩展门槛，停在两seed小试。'
    (out/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>3D关节点与骨向量对照</title><style>body{font:18px/1.7 system-ui;max-width:1050px;margin:35px auto;padding:0 20px;color:#173440}table{border-collapse:collapse;width:100%}td,th{border:1px solid #cbd8df;padding:12px;text-align:left}img{width:100%}.note{background:#fff0da;padding:15px}</style><h1>3D TCN：17点、13点、13点＋骨向量</h1><p class="note">全部分数为同一238个val片段上的AP（31个正例）。本轮不评估test，不重做2D+3D融合。CTR-GCN的Oscar运行包不受本轮修改。</p><table><tr><th>输入</th><th>Seed0</th><th>Seed1</th><th>两seed平均</th><th>两模型ensemble</th></tr>'''+table+'</table><p>'+note+'</p>'+extra+'<p>17点参考复用已完成的原始TCN，经数据、源代码、划分、超参数、设备/PyTorch版本和前向一致性检查，权重与预测重新核对。13点去除原索引1–4（眼耳），保留0、5–16。骨向量为保留坐标间的差，虚拟中心仅由肩或髋计算；并没有新增测量点。</p><p>统一先做原来的髋中心/躯干尺度归一化与缺失插值，再做镜像、选点和骨向量。骨向量在镜像之后重新计算。模型层数、宽度、训练设置不变，但第一层参数数量随输入维度改变。Meta、angles、vel及新增强均关闭。</p><p>重复使用同一个验证集，只能视为探索。未补到五seed的方案不能声称已得到五seed支持；骨向量是否额外有效，应看C与B在相同seed上的差值。</p><img src="val_curves.png" alt="Validation AP curves"><p>虚线是同seed17点参考模型的最佳AP，不是其完整学习曲线。</p><p><a href="results.json">完整记录</a> · <a href="pilot_per_seed.csv">两seed配对结果</a> · <a href="val_predictions.csv">验证集预测</a> · <a href="val_curves.pdf">曲线PDF</a></p></html>')
    print(json.dumps({k:v for k,v in result.items() if k not in ('runs','limitations')},indent=2))


if __name__=='__main__':main()
