# -*- coding: utf-8 -*-
"""Render curves, fixed GT-selected examples, and a plain-Chinese evidence report."""
from pathlib import Path
import argparse, collections, csv, html, json, time,subprocess,sys,os
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
from train import WORK,ROOT,StateModel,Pairs,expand_validation,evaluate,save_json,effective_masks

REPORT=WORK/'report'
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False

def run_folders():
    for folder in sorted((WORK/'runs').glob('*')):yield folder.name,folder
    p=WORK/'extended/EXTENSION_PROTOCOL.json'
    if p.exists():
        protocol=json.loads(p.read_text(encoding='utf-8'));variant=protocol['variant']
        folder=WORK/'extended/runs'/variant
        if folder.exists():yield 'extended_'+variant,folder

def pid_live(pid):
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        api=ctypes.WinDLL('kernel32',use_last_error=True)
        api.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];api.OpenProcess.restype=wintypes.HANDLE
        api.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
        api.CloseHandle.argtypes=[wintypes.HANDLE]
        handle=api.OpenProcess(0x1000,False,int(pid))
        if not handle:return ctypes.get_last_error()==5
        try:
            code=wintypes.DWORD()
            return bool(api.GetExitCodeProcess(handle,ctypes.byref(code))) and code.value==259
        finally:api.CloseHandle(handle)
    try:os.kill(int(pid),0);return True
    except ProcessLookupError:return False
    except PermissionError:return True

def maybe_extend():
    plan=WORK/'EXTENSION_PLAN.json'
    if not plan.exists() or (WORK/'extended/EXTENSION_DONE.json').exists():return
    active=WORK/'EXTENSION_STATUS.json'
    if active.exists():
        previous=json.loads(active.read_text())
        if previous.get('status')=='training' and pid_live(previous['pid']):
            raise RuntimeError('Continuation GPU owner is still live; observe its recorded PID instead of launching a duplicate')
    settings=json.loads(plan.read_text(encoding='utf-8'))
    if time.time()>settings['stop_at']-settings['minimum_budget_seconds']:
        save_json(WORK/'EXTENSION_STATUS.json',dict(status='skipped_no_budget',updated=time.time(),reason='preserve full evaluation and report time'))
        return
    candidates=[]
    for variant in ('baseline','factorized','factorized_scan'):
        folder=WORK/'runs'/variant
        status=json.loads((folder/'RUN_STATUS.json').read_text())
        if status.get('status')!='trained':raise RuntimeError('Matched training is incomplete before continuation selection')
        candidates.append((status['best'],variant,folder))
    score,variant,source=max(candidates,key=lambda x:x[0])
    # Only this post-matched evaluation worker owns the GPU at this point.
    with (WORK/'extension_train.log').open('a',encoding='utf-8') as log:
        child=subprocess.Popen([sys.executable,'-u',str(Path(__file__).with_name('extend_best.py')),'--source',str(source)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        while child.poll() is None:
            save_json(WORK/'EXTENSION_STATUS.json',dict(status='training',pid=child.pid,variant=variant,source=str(source),source_monitor_score=score,updated=time.time(),stop_at=settings['stop_at']))
            time.sleep(15)
        if child.returncode:
            save_json(WORK/'EXTENSION_STATUS.json',dict(status='failed',pid=child.pid,exit_code=child.returncode,updated=time.time()))
            raise RuntimeError('Extra-budget continuation failed; inspect extension_train.log')
    save_json(WORK/'EXTENSION_STATUS.json',dict(status='trained',variant=variant,source=str(source),updated=time.time()))

def curves():
    REPORT.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(14,10.5))
    found=False
    names={'baseline':'修正监督基线','factorized':'逐期语义分支','factorized_scan':'语义分支＋轻量扫描'}
    for label,folder in run_folders():
        p=folder/'history.json'
        if not p.exists():continue
        rows=json.loads(p.read_text(encoding='utf-8'));found=True;name=names.get(label,label)
        offset=0
        if label.startswith('extended_'):
            protocol=json.loads((WORK/'extended/EXTENSION_PROTOCOL.json').read_text(encoding='utf-8'))
            offset=protocol['source_step'];name='额外续训 '+protocol['variant']
        x=[offset+r['step'] for r in rows]
        color={'baseline':'#3569a8','factorized':'#d07b22','factorized_scan':'#249273'}.get(label,'#8553a3')
        init=folder/'initial_metrics.json'
        anchor=json.loads(init.read_text()) if init.exists() else None
        vx=([offset]+x) if anchor else x
        observations=([anchor]+[r['validation'] for r in rows]) if anchor else [r['validation'] for r in rows]
        axes[0,0].plot(x,[r['train']['loss'] for r in rows],label=name,color=color,marker='o',markersize=3)
        axes[0,1].plot(vx,[r['selection_macro_f1'] for r in observations],label=name,color=color,marker='o',markersize=3)
        axes[1,0].plot(vx,[r.get('sn7/stable',{}).get('f1',np.nan) for r in observations],label=name+' SN7',color=color,marker='o',markersize=3)
        axes[1,1].plot(vx,[r.get('sn7/stable_event_false_alarm',{}).get('false_positive_rate',np.nan) for r in observations],label=name+' SN7',color=color,marker='o',markersize=3)
        if any('bandon/stable' in r['validation'] for r in rows):
            axes[1,0].plot(vx,[r.get('bandon/stable',{}).get('f1',np.nan) for r in observations],linestyle='--',label=name+' BANDON',color=color,marker='x',markersize=3)
            axes[1,1].plot(vx,[r.get('bandon/stable_event_false_alarm',{}).get('false_positive_rate',np.nan) for r in observations],linestyle='--',label=name+' BANDON',color=color,marker='x',markersize=3)
    titles=['训练损失，越低越好','内选样本多任务平均 F1，越高越好','稳定建筑 F1，越高越好','稳定建筑被误判新建或拆除的比例，越低越好']
    from matplotlib.ticker import PercentFormatter
    axes[1,1].yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
    for index,(ax,title) in enumerate(zip(axes.flat,titles)):
        ax.set_title(title);ax.set_xlabel('训练迭代步数');ax.grid(alpha=.25)
        if ax.lines:
            if index>=2:ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2)
            else:ax.legend(fontsize=9)
    curve_title='原始内选记录（BANDON变化正例未纳入）；不代表独立测试精度' if (WORK/'bandon_validation_correction/PREPARED.json').exists() else '固定内选样本训练曲线；不代表独立测试精度'
    fig.suptitle(curve_title,fontsize=14);fig.tight_layout()
    fig.savefig(REPORT/'training_curves.png',dpi=170);plt.close(fig)
    # Warmup uses sampled batch losses and precedes the matched comparison.
    # Keep its own axes instead of overlaying it on per-round formal losses.
    stages=[(WORK/'WARMSTART_HISTORY.json','共同 SECOND 预热'),
            (WORK/'JOINT_WARMSTART_HISTORY.json','随后共同多源预热')]
    if any(p.exists() for p,_ in stages):
        fig,axes=plt.subplots(1,2,figsize=(13,4))
        for ax,(p,title) in zip(axes,stages):
            if p.exists():
                rows=json.loads(p.read_text(encoding='utf-8'))
                ax.plot([r['step'] for r in rows],[r['loss'] for r in rows],linewidth=1,color='#657e9c')
            ax.set_title(title);ax.set_xlabel('本预热阶段迭代步数');ax.set_ylabel('记录批次的训练损失');ax.grid(alpha=.25)
        fig.suptitle('共同初始化的两个顺序阶段；损失不代表验证准确率',fontsize=13)
        fig.tight_layout();fig.savefig(REPORT/'warmstart_curves.png',dpi=150);plt.close(fig)

def font(size=20):
    return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size)

PALETTE=np.array([[35,35,35],[60,165,245],[35,205,105],[240,70,80],[145,145,145],[240,185,40]],'uint8')

def state_images(prob,truth,dataset):
    """Categorical illustration only; scores still evaluate every raw head separately."""
    gt=np.zeros(truth['cd'].shape,'uint8');gt[truth['cd']>0]=5
    gt[truth['stable']>0]=1;gt[truth['new']>0]=2;gt[truth['dem']>0]=3
    pred=np.zeros(gt.shape,'uint8');pred[prob['stable']>=.5]=1;pred[prob['cd']>=.5]=5
    pred[(prob['new']>=.5)&(prob['new']>=prob['dem'])]=2
    pred[(prob['dem']>=.5)&(prob['dem']>prob['new'])]=3
    if dataset not in ('sn7','bandon'):gt[gt==0]=4
    unknown=(truth['valid']==0)&(truth['sv']==0)
    gt[unknown]=4;pred[unknown]=4
    return PALETTE[gt],PALETTE[pred]

def labelled_errors(prob,truth):
    """Pixel error on the union of actually supervised tasks, never missing labels."""
    result=np.zeros(truth['cd'].shape,bool);known=np.zeros_like(result)
    for task,mask in [('cd','valid'),('new','dv'),('dem','dv'),('stable','sv')]:
        v=truth[mask]>0;known|=v
        result|=((prob[task]>=.5)!=(truth[task]>0))&v
    stable=(truth['stable']>0)&(truth['sv']>0)
    result|=((prob['new']>=.5)|(prob['dem']>=.5))&stable
    return result,known

def comparison_gallery(runs,records):
    baseline=next((r for r in runs if r['name']=='baseline' and r['evaluation'].get('cases')),None)
    candidates=[r for r in runs if r['name']!='baseline' and r['evaluation'].get('cases')]
    if not baseline or not candidates:return []
    candidate=max(candidates,key=lambda r:r['info'].get('best',-1))
    left={(r['dataset'],r['sample']):(i,r) for i,r in enumerate(baseline['evaluation']['cases'])}
    right={(r['dataset'],r['sample']):(i,r) for i,r in enumerate(candidate['evaluation']['cases'])}
    sources={(r['dataset'],r['id']):r for r in records}
    folder=REPORT/'comparison';folder.mkdir(exist_ok=True);result=[]
    for number,key in enumerate(sorted(set(left)&set(right))):
        i,case=left[key];j,_=right[key];row=sources[key]
        with np.load(row['cache']) as z:
            a=z['a'];b=z['b'];truth={k:z[k] for k in ('cd','new','dem','stable','valid','dv','sv')}
        truth=effective_masks(row['dataset'],truth)
        from bandon_validation_correction import corrected_truth
        truth=corrected_truth(row,truth)
        with np.load(REPORT/'cases/baseline'/f'{i:02d}_probabilities.npz') as z:pb={k:z[k] for k in z.files}
        with np.load(REPORT/'cases'/candidate['name']/f'{j:02d}_probabilities.npz') as z:pc={k:z[k] for k in z.files}
        gt,base=state_images(pb,truth,row['dataset']);_,new=state_images(pc,truth,row['dataset'])
        eb,known=labelled_errors(pb,truth);ec,_=labelled_errors(pc,truth)
        changes=np.zeros((*eb.shape,3),'uint8');changes[eb&~ec]=(30,195,100)
        changes[~eb&ec&known]=(245,65,80);changes[eb&ec]=(245,175,30)
        panels=[('输入影像 A',a),('输入影像 B',b),('GT 标注',gt),('基线',base),('候选 '+candidate['name'],new),('改正与退化',changes)]
        canvas=Image.new('RGB',(6*300,410),'white');draw=ImageDraw.Draw(canvas)
        for k,(title,arr) in enumerate(panels):
            canvas.paste(Image.fromarray(arr).resize((300,300)),(k*300,35));draw.text((k*300+7,7),title,font=font(15),fill='black')
        corrected=int((eb&~ec).sum());regressed=int((~eb&ec&known).sum());shared=int((eb&ec).sum())
        draw.text((8,343),f'对照图：绿＝改正 {corrected:,} 像素；红＝新增错误 {regressed:,} 像素；橙＝仍然错误 {shared:,} 像素。未标注任务不计错误。',font=font(17),fill='black')
        draw.text((8,376),'输入A/B保留来源顺序；本图比较同一标注口径，不认证统一真实日期下的事件方向。',font=font(15),fill='#555555')
        path=folder/f'{number:02d}_{row["dataset"]}.png';canvas.save(path)
        result.append(dict(sample=row['id'],dataset=row['dataset'],candidate=candidate['name'],image=str(path.relative_to(REPORT)),selection=case['selection'],
            corrected_pixels=corrected,regressed_pixels=regressed,shared_error_pixels=shared,supervised_pixels=int(known.sum()),sources=row['sources']))
    save_json(folder/'COMPARISON_INDEX.json',result)
    return result

@torch.no_grad()
def cases(model,rows,variant):
    # Selection fixed by GT event coverage, plus a declared hash sample; no success-only gallery.
    selected={}
    for ds in sorted(set(r['dataset'] for r in rows)):
        group=[r for r in rows if r['dataset']==ds]
        for task in ('new','dem','stable'):
            eligible=[r for r in group if r['target_counts'].get(task,0)>0]
            if eligible:
                best=max(eligible,key=lambda r:(r['target_counts'][task],r['id']))
                selected[(best['id'],ds)]=dict(best,reason=f'{ds} 中 {task} GT 面积最大样本')
    outdir=REPORT/'cases'/variant;outdir.mkdir(parents=True,exist_ok=True)
    index=[]
    for number,row in enumerate(selected.values()):
        with np.load(row['cache']) as z:a=z['a'];b=z['b'];truth={k:z[k] for k in ('cd','new','dem','stable','valid','dv','sv')}
        truth=effective_masks(row['dataset'],truth)
        from bandon_validation_correction import corrected_truth
        truth=corrected_truth(row,truth)
        h,w=a.shape[:2];prob={k:np.zeros((h,w),np.float32) for k in ('new','dem','stable','cd')}
        for y in range(0,h,256):
            for x in range(0,w,256):
                height=min(256,h-y);width=min(256,w-x)
                pa=np.zeros((256,256,3),'uint8');pb=pa.copy()
                pa[:height,:width]=a[y:y+height,x:x+width];pb[:height,:width]=b[y:y+height,x:x+width]
                aa=torch.from_numpy(pa.transpose(2,0,1).copy()).float().cuda()[None]/255
                bb=torch.from_numpy(pb.transpose(2,0,1).copy()).float().cuda()[None]/255
                with torch.autocast('cuda'):out=model(aa,bb)
                for k in prob:prob[k][y:y+height,x:x+width]=out[k].float().sigmoid()[0,:height,:width].cpu().numpy()
        g,p=state_images(prob,truth,row['dataset'])
        error=np.zeros((h,w,3),'uint8');v=truth['dv']>0
        for task,color in [('new',(35,205,105)),('dem',(240,70,80))]:
            pp=prob[task]>=.5;t=truth[task]>0
            error[v&pp&~t]=(255,180,0);error[v&~pp&t]=(215,70,240);error[v&pp&t]=color
        if row['dataset']=='bandon':
            v=truth['valid']>0;pp=prob['cd']>=.5;t=truth['cd']>0
            error[v&pp&~t]=(255,180,0);error[v&~pp&t]=(215,70,240);error[v&pp&t]=(240,185,40)
        panels=[('输入影像 A',a),('输入影像 B',b),('GT 标注',g),('模型预测',p),('事件误差',error)]
        canvas=Image.new('RGB',(5*320,414),'white');draw=ImageDraw.Draw(canvas)
        for j,(title,arr) in enumerate(panels):
            canvas.paste(Image.fromarray(arr).resize((320,320)),(j*320,35));draw.text((j*320+8,5),title,font=font(18),fill='black')
        draw.text((8,362),'蓝＝稳定建筑  绿＝新建  红＝消失/拆除  黄＝其他变化/方向未标注  灰＝缺少GT  误差橙＝误报，紫＝漏报',font=font(16),fill='black')
        draw.text((8,387),'输入A/B保留来源顺序；方向按数据集标注解释，尚未认证统一真实事件方向。',font=font(15),fill='#555555')
        path=outdir/f'{number:02d}_{row["dataset"]}.png';canvas.save(path)
        index.append(dict(image=str(path.relative_to(REPORT)),sample=row['id'],dataset=row['dataset'],selection=row['reason'],sources=row['sources']))
        np.savez_compressed(outdir/f'{number:02d}_probabilities.npz',**prob)
    save_json(outdir/'index.json',index)
    return index

def final_evaluation():
    torch.set_num_threads(4)
    rows=json.loads((WORK/'manifest.json').read_text(encoding='utf-8'))
    status={}
    for label,folder in run_folders():
        ck=folder/'best.pth'
        if not ck.exists():continue
        destination=folder/'FULL_EVALUATION.json'
        if destination.exists():
            status[label]=json.loads(destination.read_text(encoding='utf-8'));continue
        payload=torch.load(ck,map_location='cpu');model=StateModel(payload['variant']).cuda();model.load_state_dict(payload['model']);model.eval()
        result=dict(checkpoint=str(ck),checkpoint_epoch=payload['epoch'],checkpoint_step=payload['step'],threshold=.5,test_images_read=0,variant=payload['variant'],extra_budget=label.startswith('extended_'))
        for split in ('validation','evaluation'):
            expanded=expand_validation([r for r in rows if r['split']==split])
            if not expanded:continue
            loader=DataLoader(Pairs(expanded),batch_size=4,num_workers=2,pin_memory=True)
            print('EVALUATING',label,split,len(expanded),flush=True)
            result[split]=dict(windows=len(expanded),metrics=evaluate(model,loader,torch.device('cuda'),temporal=True))
        result['cases']=cases(model,[r for r in rows if r['split']=='validation'],label)
        save_json(destination,result);status[label]=result
        del model;torch.cuda.empty_cache()
    return status

def render(final=False):
    curves();REPORT.mkdir(parents=True,exist_ok=True)
    protocol=json.loads((WORK/'PROTOCOL.json').read_text(encoding='utf-8')) if(WORK/'PROTOCOL.json').exists() else {}
    audits=json.loads((WORK/'LABEL_AUDIT.json').read_text(encoding='utf-8')) if(WORK/'LABEL_AUDIT.json').exists() else {}
    records=json.loads((WORK/'manifest.json').read_text(encoding='utf-8')) if(WORK/'manifest.json').exists() else []
    rows=[];runs=[]
    for label,folder in run_folders():
        info=json.loads((folder/'RUN_STATUS.json').read_text()) if(folder/'RUN_STATUS.json').exists() else {}
        p=folder/'FULL_EVALUATION.json';result=json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
        runs.append(dict(name=label,info=info,evaluation=result,extra_budget=label.startswith('extended_')))
        for split in ('validation','evaluation'):
            for task,m in result.get(split,{}).get('metrics',{}).items():
                if isinstance(m,dict):rows.append(dict(model=label,split=split,task=task,**m))
    if rows:
        with (REPORT/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    stat=audits.get('second_job',[])
    counts=collections.Counter((r['dataset'],r['split']) for r in records)
    second_split_description=protocol.get('second_split_source','准备中')
    if second_split_description=='new internal train split; historical validation manifest not located':
        second_split_description='本轮从原训练来源重新划分内选组；未找到历史验证划分清单，不能保证与历史实验完全隔离。'
    title='时序建筑变化训练最终报告' if final else '时序建筑变化训练进展报告'
    lines=[f'# {title}','',f'生成时间：{time.strftime("%Y-%m-%d %H:%M:%S")}（本机北京时间）。','',
        '本轮目标是减少稳定建筑被误报为变化，并提高新建、拆除方向的判断能力。模型仍为研究候选，尚未据此替换城市应用中的冻结模型。','',
        '## 数据和标签核查','',
        f'SECOND 核查了 {len(stat)} 个训练来源影像对。同类但标注发生变化的像素共 {sum(r.get("same_class_changed",0) for r in stat):,} 个；原先用类别不等生成变化标签，与现有 GT_CD 不一致的像素共 {sum(r.get("old_cd_mismatch",0) for r in stat):,} 个。这两个统计来自本次实际读取的标签，建筑类别的进一步核查见后文。','',
        'SECOND 的 0 表示未变化，但没有给出该处完整地类。新训练采用原 GT_CD，未变化区域不参与逐期地类分类。建筑类编号沿用已有人工核验的 5。','',
        '|数据|分组|原生512像素缓存块数|','|---|---|---:|']
    lines += [f'|{ds}|{split}|{n}|' for(ds,split),n in sorted(counts.items())]
    lines += ['',f'SECOND 划分来源：{second_split_description}',
        'S2Looking 使用原 train/val。本轮不读取公共 test 影像。SpaceNet7 只使用继承协议中的 TRAIN AOI，再按 AOI 分成训练、内选和评价组；这些原训练 AOI 曾用于历史研究，因此本次评价不能冒称从未暴露的独立测试。SECOND 内部分组也不能证明城市或场景完全隔离。','',
        'SpaceNet7 监督的是建筑轮廓标注的持续存在和进入/退出。图像 alpha 有效不等于云、阴影已经认证；其“消失”不自动证明物理拆除。它原生分辨率约4米，分开报告指标，不把它的分数冒称亚米级精度。边缘与重叠不同身份区域从对应损失中排除。','',
        'BANDON 使用作者 train/val 配对清单，原生2048影像切成512块。屋顶类别1由作者代码核对，逐期屋顶GT用于存在性；提供的变化GT用于二值变化；未变化且两期共同屋顶区域用于stable。原GT确认未变化的有效像素也为新建、拆除提供负监督；变化区域缺少方向标注，仍不参与方向损失。屋顶差分不生成方向正例。stable在这里指共同可见屋顶区域，不是地面轮廓或所有同栋区域。','',
        '## 比较了什么','',
        '原始三版共用同一份多源预热权重，其ResNet34编码器最初来自ImageNet；同时共用seed=20261125、训练来源、采样权重、裁剪和时间交换增强。baseline是本轮重新训练的对照，旧城市冻结权重需另做同范围回放。baseline 保留融合后共用解码的结构，并增加可比较的稳定建筑和存在性输出；factorized 为每一期独立解码语义与建筑存在性，并约束存在性和事件相互一致；factorized_scan 再加入上一轮的轻量交错扫描。这是自研对照，不是完整复现 ChangeMask 或官方 ChangeMamba。extended_开头的版本从内选最佳检查点额外续训，预算不同，不能将其收益单独归因于结构。','',
        '本轮网络每次输入两期影像，SpaceNet7多期标注拆成相邻入选日期对用于训练。之后再串联这些日期对，单独检查持续存在建筑的多期跳变。它还不是一次联合读取整条长序列的模型，也未完成整栋建筑身份追踪训练。','',
        '训练影像按数据源加权抽样；每轮2048个原生256裁剪，并不是遍历全部数据的一轮。实际步数和轮次如下。各模型如受时间限制，必须结合步数比较。最终模型按固定内选样本的多任务平均 F1 选取，完整评价仅用于报告。','',
        '|版本|状态|训练轮次|训练迭代步数|最佳内选平均F1|','|---|---|---:|---:|---:|']
    correction_file=WORK/'bandon_validation_correction/PREPARED.json'
    if correction_file.exists():
        correction=json.loads(correction_file.read_text(encoding='utf-8'))
        insertion=lines.index('## 比较了什么')
        lines[insertion:insertion]=['BANDON验证编码复核发现：作者训练标签使用0/1，验证清单中的原始标签使用0/255。此前读取把验证集255误当忽略区，导致变化正例未计入。最终完整验证已另行按0＝未变化、255＝变化重新计算四组指标并重画案例；原始缓存、训练权重和旧评价记录均保留。训练数据未因这次修正改变。',
            '需要保留一个限制：这轮训练时的固定内选监测沿用了旧验证口径，因此BANDON变化正例没有参与当时的选模。最终报告不据修正后的全量分数重新挑权重；下一轮应在修正后的内选口径上从头做同预算对照。[编码说明](https://github.com/fitzpchao/BANDON/issues/3)，[Open-CD验证配置](https://github.com/likyoo/open-cd/blob/main/configs/_base_/datasets/bandon.py)。','']
    insertion=lines.index('## 比较了什么')
    lines[insertion:insertion]=['方向核验还发现：S2Looking论文图2把Image1示例标为2020、Image2标为2017，标签1/2分别表示新建/拆除。因此文件编号不是“较早→较晚”的保证。本轮直接按Image1、Image2槽位与其他来源联合训练，尚未统一并核验全部来源的真实日期方向。这里S2新建、拆除分数只表示对作者对应标签的拟合，不能据此认证统一前后期输入时的物理事件方向。案例统一标为输入A、B，保留原输入顺序。[原论文图2](https://arxiv.org/pdf/2107.09244)。',
        '下一轮优先统一S2Looking等来源的日期顺序、方向标注和存在性约束，并在正确BANDON内选基准上重新预热、同预算训练；然后再判断增加扫描结构是否有效。本轮保留为可复核研究结果，方向输出尚未通过城市应用资格核验。','']
    for run in runs:
        r=run['info'];lines.append(f'|{run["name"]}|{r.get("status","运行中")}|{r.get("epochs",r.get("epoch","—"))}|{r.get("step","—")}|{r.get("best",0):.4f}|')
    if (WORK/'OPTIMIZER_NUMERICS_AUDIT.json').exists():
        numerics=json.loads((WORK/'OPTIMIZER_NUMERICS_AUDIT.json').read_text(encoding='utf-8'))
        lines+=['','另从每组已完成训练的末轮优化器状态核对实际更新次数。混合精度会在梯度溢出时跳过更新，因此迭代次数不完全等于参数更新次数；这些统计属于数值检查，不是准确率。最佳及末轮模型张量均检查为有限值。','',
                '|版本|完成的训练迭代|优化器实际更新|混合精度保护跳过|','|---|---:|---:|---:|']
        for item in numerics['runs']:
            lines.append(f'|{item["run"]}|{item["iterations"]}|{item["actual_optimizer_updates"]}|{item["amp_skipped_iterations"]}|')
    lines+=['','参考仓库与本轮实现的对应关系如下。以下是方法借鉴与后续方向，不引用作者公开分数作为本轮实测结果。','',
        '|研究或仓库|针对的问题|本轮实际采用及边界|','|---|---|---|',
        '|[ChangeMask，ISPRS 2022](https://github.com/Z-Zheng/pytorch-change-models/blob/main/torchange/models/changemask.py)|单期语义与跨期变化需要分别学习|借鉴逐期语义解码与变化解码分工；本轮使用自有FPN及事件约束，没有复现作者完整网络和损失。|',
        '|[ChangeMamba，TGRS 2024](https://github.com/ChenHongruixuan/ChangeMamba)|学习空间与时间的共同关系|作者SECOND任务对应MambaSCD。本轮仅测试自有轻量交错扫描，仍用ResNet34；未复现VMamba和官方selective-scan内核。|',
        '|[BANDON / MTGCDNet](https://github.com/fitzpchao/BANDON)|斜视角、屋顶偏移导致假变化|本轮使用其原始配对、变化及逐期屋顶GT。作者另有偏移和跨期流监督，本轮未接入，也未训练完整MTGCDNet。|',
        '|[ChangeStar2，IJCV 2024](https://github.com/Z-Zheng/pytorch-change-models)|进一步利用只有单期标注的影像|作为后续利用已有单期建筑GT的候选路线，本轮未实现或训练，不能声称已有收益。|','',
        '后续优先检查最终案例中剩余误差：如果主要是假位移，优先补充BANDON几何监督；如果主要是存在性和方向矛盾，优先完善逐期分支与事件约束；若需要完整MambaSCD对照，再按作者环境单独复现。当前作者说明仅在Linux测试，不能把本轮Windows轻量版本称为官方复现。']
    lines+=['','下一轮应先统一时间方向与BANDON验证编码，再重建内选基准、共同预热和同预算对照。当前数据协议缺口尚未排除，仅增加网络结构不能据此证明真实方向更准确。',
        '针对稳定状态的下一步，是在SpaceNet7有GT且连续存在的同身份区域中，训练至少三个相连区间的存在性一致性；已标注新建、退出和无效区域应关闭这项稳定约束，避免把真实变化强行抹平。本轮尚未训练这项长序列约束，最终多期案例和跳变、漏判指标用于判断它是否值得下一轮验证。',
        '各任务应分别保留真实检查点，并在固定同一批本地标注上验收组合后的实际输出，再检查城市规则是否覆盖新模型判断；不同任务的历史峰值不能拼成一份尚未运行的整体精度。']
    if (WORK/'SCAN_LEARNING_CHECK.json').exists():
        scan_check=json.loads((WORK/'SCAN_LEARNING_CHECK.json').read_text())
        lines+=['',f'另对第 {scan_check["checkpoint_epoch"]} 轮扫描版实际权重做了检查：三个新增扫描层原本为零的输出投影均已更新为非零，且数值有效，说明它们已参与学习。这个检查只排除“一直停用”的情况，是否提高准确率仍看同预算指标和案例。记录见 SCAN_LEARNING_CHECK.json。']
    bn_file=WORK/'bn_recalibration/PROTOCOL.json'
    if bn_file.exists():
        bn=json.loads(bn_file.read_text(encoding='utf-8'))
        if bn.get('status')=='screened':
            decision='未达到预设的1个百分点改善筛选线，未纳入正式候选和完整评价' if not bn['eligible_for_gpu_confirmation'] else '仅通过CPU筛选，尚需GPU确认与完整评价'
            lines+=['',f'附加BN诊断：在权重副本上，仅用128个训练缓存块的512个成对窗口重估 {bn["bn_layers"]} 层BatchNorm运行统计量，可学习参数哈希保持不变。同一CPU固定监测集F1由 {bn["before_cpu_macro"]:.5f} 变为 {bn["after_cpu_macro"]:.5f}（{bn["cpu_macro_gain"]*100:+.2f}个百分点），{decision}。该诊断的输入、原始及重估权重和指标均另存，不覆盖主实验。这个分数属于诊断监测，不是完整验证结果。']
    peaks=[]
    for label,folder in run_folders():
        history_file=folder/'history.json'
        if not history_file.exists():continue
        history=json.loads(history_file.read_text(encoding='utf-8'))
        if not history:continue
        joint=max(history,key=lambda r:r['validation']['selection_macro_f1'])
        for task in ('s2looking/new','s2looking/dem','bandon/stable','sn7/stable'):
            supported=[r for r in history if r['validation'].get(task,{}).get('support',0)>0]
            if not supported:continue
            peak=max(supported,key=lambda r:r['validation'][task]['f1'])
            peaks.append(dict(model=label,task=task,peak_epoch=peak['epoch'],peak_f1=peak['validation'][task]['f1'],
                joint_epoch=joint['epoch'],joint_f1=joint['validation'][task]['f1']))
    if peaks:
        lines+=['','不同任务的峰值可能落在不同轮次。下面同时列出各任务的内选峰值，以及整体选中检查点在该任务上的表现，便于识别多任务取舍。各任务峰值不能拼接成同一模型的精度；这里只作诊断，不宣称所有峰值对应权重都已单独保存。','',
                '|版本|固定内选任务|该任务峰值轮|峰值F1|整体选中轮|该轮任务F1|','|---|---|---:|---:|---:|---:|']
        for r in peaks:lines.append(f'|{r["model"]}|{r["task"]}|{r["peak_epoch"]}|{r["peak_f1"]:.4f}|{r["joint_epoch"]}|{r["joint_f1"]:.4f}|')
        save_json(REPORT/'TASK_PEAK_DIAGNOSTIC.json',peaks)
    extension_protocol=WORK/'extended/EXTENSION_PROTOCOL.json'
    if extension_protocol.exists():
        ep=json.loads(extension_protocol.read_text(encoding='utf-8'))
        extra=next((r for r in runs if r['extra_budget']),None)
        extra_steps=extra['info'].get('step',0) if extra else 0
        lines+=['',f'额外续训从 {ep["variant"]} 的第 {ep["source_epoch"]} 轮最佳权重开始，沿用相同数据和学习率，重新设定AdamW优化器。额外训练迭代为 {extra_steps:,} 步，这一路径的迭代步数为起点 {ep["source_step"]:,} 加额外 {extra_steps:,}。该阶段最多90个抽样轮，06:45停止，为完整评价与报告预留75分钟。其效果属于更多训练预算下的结果。']
    elif (WORK/'EXTENSION_PLAN.json').exists():
        state=json.loads((WORK/'EXTENSION_STATUS.json').read_text()) if(WORK/'EXTENSION_STATUS.json').exists() else {}
        lines+=['','计划在同预算对照后续训固定内选最好的版本，最晚06:45结束；若剩余训练时间不足45分钟则跳过，以保留完整评价和报告时间。当前状态：'+state.get('status','等待三版同预算对照完成')+'。']
    lines += ['','## 训练曲线','','![训练曲线](training_curves.png)','',
        '训练损失表示模型与训练标签的差距；下降说明模型在学习。不同阶段和结构的损失包含项不同，不能只按loss高低判断谁更准确。F1同时考虑漏报和误报，越高越好。稳定建筑误报率衡量本来持续存在的建筑像素被判成新建或拆除的比例，越低越好。曲线使用固定内选样本，并不直接等于最终全量验证结果。','',
        '## 完整评价指标','',
        '所有版本使用固定0.5阈值，未在评价组上调阈值。P表示预测中有多少是真的，R表示真实目标找回了多少。IoU衡量预测区域与GT区域的交集占两者并集的比例，越高越好。stable 指稳定建筑，不包含大量稳定非建筑背景。表中“stable_event_false_alarm”的误报率最贴近稳定建筑被误判事件的问题。','',
        '|模型|分组|数据/任务|P|R|F1|IoU|误报率|GT阳性像素|有效像素计次|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    if correction_file.exists():
        insertion=lines.index('## 完整评价指标')
        lines[insertion:insertion]=['曲线和各任务峰值表保留训练当时的原始内选记录，BANDON变化正例编码问题没有追改这些历史记录；下方完整评价表与案例使用纠正后的标签。两种口径的BANDON分数不能直接混作同一条曲线。','']
    if (REPORT/'warmstart_curves.png').exists():
        insertion=lines.index('## 完整评价指标')
        lines[insertion:insertion]=['共同预热发生在正式对照之前，下面另图展示；它记录的是抽样批次损失，不能与上图逐轮平均损失直接比较。','',
            '![共同预热曲线](warmstart_curves.png)','']
    for r in rows:
        if r['pixels']==0:continue
        if not r['support'] and not any(r['task'].endswith(k) for k in ('stable_event_false_alarm','temporal_presence_flicker','temporal_stable_missing')):continue
        values='|'.join(f'{r[k]:.4f}' for k in ('precision','recall','f1','iou')) if r['support'] else '—|—|—|—'
        lines.append(f'|{r["model"]}|{r["split"]}|{r["task"]}|{values}|{r["false_positive_rate"]:.4f}|{r["support"]:,}|{r["pixels"]:,}|')
    if not rows:lines+=['','完整评价尚未完成，不填写估计分数。']
    lines+=['','有效像素计次按任务可用的GT累计，不是独立建筑数量。stable_event_false_alarm 的分母只含真实稳定建筑像素；事件GT阳性为0是因为这些位置本来不应发生事件，不表示没有评价样本。',
        '多期稳定性另外检查至少3个连续区间、始终有稳定建筑GT的像素。temporal_presence_flicker 的误报率表示这些像素的存在性预测在相邻入选观测之间发生切换的比例，分母为像素跨期比较计次，发生一次切换也会计入；temporal_stable_missing 表示它们被漏判为无建筑的比例，分母为像素日期观测计次。同一像素可在多个日期被计入。两项均越低越好，只覆盖GT持续存在且共同有效的部分，不代表全部建筑身份追踪精度。',
        '这条多期序列取第一个区间的前期预测，再依次取各区间的后期预测；它没有另外统计同一日期在相邻影像对中重复推理时是否一致。因此，较低的切换率仍不能证明所有配对方式下都稳定，也不能代替整栋建筑的身份匹配验收。']
    warm=WORK/'SECOND_WARMSTART_DONE.json'
    if warm.exists():
        info=json.loads(warm.read_text())
        lines+=['',f'共同初始化在数据准备期间，先用当时已准备的 {info["training_pairs"]} 个 SECOND 训练对快照完成 {info["steps"]} 步监督预热。三个版本都从同一预热权重开始，原始 ImageNet 初始化另存。预热阶段没有测试数据，也不能仅凭预热损失声称准确率提升。']
    joint=WORK/'JOINT_WARMSTART_DONE.json'
    if joint.exists():
        info=json.loads(joint.read_text())
        lines+=['',f'随后继续使用已准备的 SECOND、S2Looking、BANDON 训练缓存快照完成共同多源预热 {info["steps"]} 步，三个正式对照都使用其末轮作为相同起点。该阶段也不使用验证或测试影像。实际缓存清单和训练源数量保存在 JOINT_WARMSTART_PROTOCOL.json。']
    building=WORK/'SECOND_BUILDING_LABEL_AUDIT.json'
    if building.exists():
        info=json.loads(building.read_text())
        lines+=['',f'进一步按已核验的建筑类别5统计，{info["affected_pairs"]} 对影像中有 {info["building_same_class_changed_pixels"]:,} 个像素属于“两期都标为建筑，但GT_CD标为发生变化”。这些监督已保留；仅凭它们不能判定具体是拆除重建、改建或其他建筑变化。']
    base=next((r for r in runs if r['name']=='baseline' and r['evaluation'].get('validation')),None)
    if base:
        bm=base['evaluation']['validation']['metrics']
        available=[r for r in runs if r['evaluation'].get('validation')]
        winner=max(available,key=lambda r:r['info'].get('best',-1))
        wm=winner['evaluation']['validation']['metrics']
        chosen_epoch=winner['evaluation']['checkpoint_epoch'];chosen_step=winner['evaluation']['checkpoint_step']
        chosen_source_step=0
        if winner['extra_budget']:
            chosen_source_step=json.loads((WORK/'extended/EXTENSION_PROTOCOL.json').read_text())['source_step']
        simple=['## 先看结果','',f'按预先固定的内选样本和选模规则，本轮选中 **{winner["name"]}**。完整验证分数用于说明效果，未用SN7评价组调模型。']
        if correction_file.exists():
            simple+=['','BANDON验证标签的0/255编码问题已在最终完整验证和案例中修正。但本轮训练时的内选监测排除了这些变化正例，因此保留选模局限，不能把这轮结果称为已找到最优版本。具体修正及旧记录见后文。']
        simple+=['','还有一项关键限制：S2Looking影像编号不保证按日期从早到晚，本轮未完成多来源方向统一。下面的新建、拆除指标按作者标签口径解释，尚不能证明城市影像按真实先后输入时的事件方向正确。']
        simple+=['',f'实际入选文件来自该阶段第 **{chosen_epoch}** 个抽样轮、**{chosen_step:,}** 个训练迭代步。共同预热之后，这份权重的入选训练路径累计为 **{chosen_source_step+chosen_step:,}** 步；最佳与末轮权重分别保存。']
        simple+=['','先并列查看你关心的重点任务。综合分还包含SECOND等数据的二值变化任务，因此其排名可能与下面几项不同。这里每行使用该版本同一份入选权重的完整验证结果。','',
            '|版本|S2新建F1|S2拆除F1|BANDON稳定屋顶F1|稳定屋顶事件误报率|SN7稳定F1|SN7多期跳变率|SN7持续建筑漏判率|',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for run in available:
            cm=run['evaluation']['validation']['metrics']
            def key_value(task,metric='f1',rate=False):
                item=cm.get(task,{})
                if not item.get('pixels',0) or (metric=='f1' and not item.get('support',0)):return '—'
                return f'{item[metric]*100:.3f}%' if rate else f'{item[metric]:.4f}'
            values=[key_value('s2looking/new'),key_value('s2looking/dem'),key_value('bandon/stable'),
                key_value('bandon/stable_event_false_alarm','false_positive_rate',True),key_value('sn7/stable'),
                key_value('sn7/temporal_presence_flicker','false_positive_rate',True),
                key_value('sn7/temporal_stable_missing','false_positive_rate',True)]
            label=run['name']+('（综合规则入选）' if run is winner else '')
            simple.append('|'+label+'|'+'|'.join(values)+'|')
        if 'bandon/stable_event_false_alarm' in bm and 'bandon/stable_event_false_alarm' in wm:
            before=bm['bandon/stable_event_false_alarm']['false_positive_rate']*1000
            after=wm['bandon/stable_event_false_alarm']['false_positive_rate']*1000
            simple+=['',f'在BANDON有GT的共同稳定屋顶区域，每1000个稳定像素中，基线约有 **{before:.1f}** 个被误报为新建或拆除；所选版本约为 **{after:.1f}** 个。这里数的是像素，不能解释成1000栋建筑。']
        for split,label in (('validation','内选来源的完整验证'),('evaluation','另留5个历史TRAIN来源AOI的评价')):
            old=base['evaluation'].get(split,{}).get('metrics',{})
            new=winner['evaluation'].get(split,{}).get('metrics',{})
            missing='sn7/temporal_stable_missing';flicker='sn7/temporal_presence_flicker'
            if old.get(missing,{}).get('pixels',0) and new.get(missing,{}).get('pixels',0):
                simple+=['',f'SpaceNet7的{label}中，GT持续存在建筑的按日期漏判率由 **{old[missing]["false_positive_rate"]*100:.2f}%** 变为 **{new[missing]["false_positive_rate"]*100:.2f}%**；相邻入选观测间的跳变率由 **{old[flicker]["false_positive_rate"]*100:.2f}%** 变为 **{new[flicker]["false_positive_rate"]*100:.2f}%**。']
        simple+=['','持续把建筑判成“无建筑”也可能得到较低跳变率，所以必须结合漏判率、稳定F1和事件误报一起判断，不能只凭一项低误报率宣布stable问题已解决。']
        if winner['name']!='baseline':
            differences={k:wm.get('s2looking/'+k,{}).get('f1',0)-bm.get('s2looking/'+k,{}).get('f1',0) for k in ('new','dem')}
            simple+=['',f'S2Looking新建F1变化 **{differences["new"]*100:+.2f}个百分点**，拆除F1变化 **{differences["dem"]*100:+.2f}个百分点**。正数表示改善，负数表示退化。应同时检查稳定误报和真实变化的找回情况。']
        else:simple+=['','新增结构没有在本轮固定内选规则下超过基线；报告保留这一结果，不把结构更复杂当成准确率更高。']
        for task,label in (('new','新建'),('dem','拆除')):
            metric=wm.get('s2looking/'+task,{})
            if metric.get('support',0)>0:
                simple+=['',f'S2Looking完整验证中，每1000个作者GT标为{label}的像素，所选模型约能找回 **{metric["recall"]*1000:.0f}** 个；每1000个被模型判为{label}的像素，约 **{metric["precision"]*1000:.0f}** 个与作者GT一致。这是像素层面的统计，不是建筑栋数，也没有独立认证统一真实日期下的事件方向。']
        simple+=['','这轮结果支持公开数据上的研究比较。是否适合实际城市应用，还需用本地独立标注和现有规则的端到端回放确认。','']
        lines[6:6]=simple
        lines+=['','## 与基线相比的实际变化','','下表比较同一完整验证范围，数值为候选减基线。F1为正表示提高；稳定建筑误报率为负表示改善。它们是本次点估计，尚无多随机种子置信区间。','',
                '|候选|平均F1变化|S2新建F1变化|S2拆除F1变化|SN7稳定F1变化|SN7稳定事件误报率变化|','|---|---:|---:|---:|---:|---:|']
        for run in runs:
            cm=run['evaluation'].get('validation',{}).get('metrics',{})
            if run['name']=='baseline' or not cm:continue
            delta=lambda task,metric:cm.get(task,{}).get(metric,float('nan'))-bm.get(task,{}).get(metric,float('nan'))
            lines.append(f'|{run["name"]}|{cm["selection_macro_f1"]-bm["selection_macro_f1"]:+.4f}|{delta("s2looking/new","f1"):+.4f}|{delta("s2looking/dem","f1"):+.4f}|{delta("sn7/stable","f1"):+.4f}|{delta("sn7/stable_event_false_alarm","false_positive_rate"):+.4f}|')
    lines += ['','## 案例展示','',
        '展示样本按各数据源新建、拆除、稳定 GT 面积选择，保留固定选择规则，不能据此推断总体精度。灰色表示该处缺少相应状态GT或无效，但仍可能有二值未变化标注；错误统计按各输出头实际可用的GT分别计算。橙色误差是误报，紫色误差是漏报；两者都应检查。']
    temporal_index=REPORT/'temporal_case/GALLERY_INDEX.json'
    if temporal_index.exists():
        gallery=json.loads(temporal_index.read_text(encoding='utf-8'))
        lines+=['','先看一处多期稳定建筑：从三个相连区间中按持续建筑GT面积最大选择同一256窗口，固定为四个来源合成月；不按模型改进挑选。黄线是共同持续建筑GT，绿表示该GT区域被识别为有建筑，红表示漏判。只评价这些已知持续区域，灰色不评价。每行使用同一份入选权重，方便同时观察一直漏判和来回跳变。','',
            f'![四个来源月的稳定性案例]({gallery["image"]})','',
            '图中数字只属于这个GT预选窗口的单窗口推理，不替代完整评价表。SpaceNet7约4米，来源月不是精确拍摄日，也没有据此认证整栋建筑身份。']
    comparisons=comparison_gallery(runs,records)
    if comparisons:
        lines+=['','下面先将同一个样本的基线和内选分数最高的其他训练版本放在一起，后者可能包含额外续训。对照图的绿色表示改正，红色表示新增错误，橙色表示两版仍然错误。这些样本按GT选择，未按模型改进幅度挑选。分类图按新建/拆除、其他变化、稳定的显示优先级合成；指标仍分别评价原始输出头。']
        for case in comparisons:
            lines+=['',f'**{case["dataset"]} / {case["sample"]}**，候选为 {case["candidate"]}。',f'![同图前后对照]({case["image"]})']
    for run in runs:
        for case in run['evaluation'].get('cases',[]):
            lines+=['',f'**{run["name"]} / {case["sample"]}**。选择依据：{case["selection"]}。',f'![案例]({case["image"]})']
    lines += ['','## 结果能说明什么','',
        '只有在新建、拆除与稳定建筑指标共同改善时，才支持综合提升。某项提升、另一项退化，需要按业务代价取舍。单次随机种子、历史训练来源上的结果不能证明跨城市稳定提升。尚未完成本地独立事件标注验证，也没有以本次像素指标证明物理身份追踪准确率。',
        '现有城市规则的端到端影响仍需用同一批本地样本回放；本报告首先评价新模型的原始输出，不能把它写成整套城市产品已经达到的精度。','',
        '## 复现与来源','',
        f'运行目录：`{WORK}`。协议、初始权重哈希、逐轮历史、最佳/末轮权重、原始指标CSV与案例概率图均在此保存。',
        '[SECOND 官方说明](https://captain-whu.github.io/SCD/)；[ChangeMask/ChangeStar 作者仓库](https://github.com/Z-Zheng/pytorch-change-models)；[ChangeMamba](https://github.com/ChenHongruixuan/ChangeMamba)；[SpaceNet7 官方任务](https://spacenet.ai/sn7-challenge/)。','']
    if base:
        checkpoint=winner['evaluation']['checkpoint']
        inference_checkpoint=checkpoint
        if final:
            import hashlib
            checkpoint_path=Path(checkpoint).resolve()
            archive=Path('F:/亚米遥感系统/05_训练记录与模型/按模块管理/06_变化识别/TEMPORAL_20261125_OVERNIGHT')
            inference_checkpoint=str(archive/checkpoint_path.relative_to(WORK.resolve()))
            save_json(REPORT/'MODEL_HANDOFF.json',dict(
                selected_run=winner['name'],
                variant=winner['name'].removeprefix('extended_'),
                selection_rule='highest fixed monitor macro F1; full evaluation not used for selection',
                selection_score=winner['info']['best'],extra_budget=winner['extra_budget'],
                checkpoint_epoch=chosen_epoch,checkpoint_step=chosen_step,
                source_checkpoint_step=chosen_source_step,
                post_warmstart_selected_path_steps=chosen_source_step+chosen_step,
                working_checkpoint=str(checkpoint_path),
                archived_checkpoint=inference_checkpoint,
                checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                repository=str(ROOT),python_executable=sys.executable,
                archived_source_snapshot=str(archive/'source_snapshot'),
                inference_script='research/temporal_tracking/overnight_20261125/predict_pair.py',
                production_promotion=False,
                directional_temporal_order_status='unqualified_mixed_source_order',
                directional_heads_are_source_protocol_scores=True,created=time.time()))
        lines+=['## 在新影像对上复跑','',
            '本轮权重有专用研究推理入口。按实际先后提供两期同格网影像，工具严格重载权重并输出六个概率头、有效区、权重哈希和输入记录。它不自动套用旧城市阈值或替换冻结模型。','',
            '```powershell',f'Set-Location "{ROOT}"',"$env:PYTHONPATH = 'src'",
            f'& "{sys.executable}" research/temporal_tracking/overnight_20261125/predict_pair.py --checkpoint "{inference_checkpoint}" --t1 "较早影像路径" --t2 "较晚影像路径" --output "新的输出目录"',
            '```','',
            '如果知道真实拍摄日期，可另外提供 --date1 YYYY-MM-DD --date2 YYYY-MM-DD；同日或反向日期会被拒绝。缺少日期时明确标记未定日期研究影像对，不推断具体事件时间。入口供不超过约1677万像素的AOI切片验证，整市运行需要另行绑定分窗调度和质量验收。','']
    (REPORT/'训练报告.md').write_text('\n'.join(lines),encoding='utf-8')
    # Standalone HTML embeds every image, so it can be shared without missing assets.
    import base64,re
    text='\n'.join(lines)
    try:
        import markdown
        body=markdown.markdown(text,extensions=['tables'])
    except ImportError:
        body='<pre>'+html.escape(text)+'</pre>'
    def embed(match):
        p=REPORT/match.group(1)
        if not p.is_file():return match.group(0)
        return 'src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'"'
    body=re.sub(r'src="([^\"]+\.png)"',embed,body)
    (REPORT/'训练报告.html').write_text('<!doctype html><meta charset="utf-8"><title>'+title+'</title><style>body{max-width:1250px;margin:35px auto;font:16px/1.75 "Microsoft YaHei",sans-serif;color:#17212d;padding:20px}img{max-width:100%}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:5px}th{background:#edf2fa}pre{white-space:pre-wrap}</style>'+body,encoding='utf-8')
    save_json(REPORT/'REPORT_STATUS.json',dict(final=final,generated=time.time(),models=[r['name'] for r in runs],full_evaluations=sum(bool(r['evaluation']) for r in runs)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--evaluate',action='store_true');p.add_argument('--final',action='store_true');a=p.parse_args()
    if a.evaluate:
        maybe_extend()
        final_evaluation()
    if a.final:
        from bandon_validation_correction import finalize
        finalize(sys.modules[__name__])
        from audit_optimizer_numerics import audit
        audit()
    render(a.final)
