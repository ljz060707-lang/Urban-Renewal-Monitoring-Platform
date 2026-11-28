"""Render evidence-backed snapshot; never mix monitor and full-validation scores."""
from pathlib import Path
import datetime, html, json, os

ROOT=Path(__file__).resolve().parents[3]
WORK=ROOT/'work'
OUT=WORK/'temporal_until0900_20261128'


def read(path):
    return json.loads(path.read_text('utf8')) if path.exists() else None


def number(value):return '—' if value is None else f'{100*value:.2f}%'


def table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(v)+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table>'


def main():
    OUT.mkdir(exist_ok=True)
    created=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')
    body='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>时序优化夜间实验总览</title>
<style>body{max-width:1150px;margin:35px auto;padding:0 20px;font:16px/1.7 "Microsoft YaHei",sans-serif;color:#183044;background:#f5f7fa}h1,h2{color:#123b52}table{border-collapse:collapse;width:100%;background:white;margin:18px 0}td,th{border:1px solid #dce3e8;padding:9px;text-align:left}th{background:#e7eff5}aside{padding:14px;background:#fff1d7;border-left:4px solid #bd8000}.card{padding:18px;background:white;margin:18px 0;border-radius:8px}a{color:#1565a0}</style>
<h1>时序优化夜间实验总览</h1>'''
    body+='<p>截止：2026-11-28 09:00（新加坡时间）｜本页快照生成：'+created+'</p>'
    body+='<aside>尚无新的整体模型晋升。训练集拟合、固定监测子集和完整开发验证分开呈现。公开数据内部验证不是独立城市验收；没有读取Test/Holdout来调参。</aside>'
    final_audit=read(OUT/'FINAL_AUDIT.json')
    if final_audit:
        body+='<div class="card"><h2>本轮已收尾：5000步终点</h2><p>训练在截止前完成，16个续训检查点及源/父权重完整性已核验；没有晋升。下表仅为SN7内部验证终点。区域权重方案仅CPU数学验证通过，GPU和正式训练被截止保护阻止。</p>'
        last=read(WORK/'temporal_brightness_long_20261128_v1/RESULTS.json')['final']['validation']['metrics']
        ref=read(WORK/'temporal_presence_features_20261128_v1/PARENT.json')['metrics']
        final_rows=[]
        for key,label,metric in [('new','新建F1','f1'),('dem','拆除F1','f1'),('stable','stable F1','f1'),('temporal_stable_missing','持续建筑漏判↓','false_positive_rate'),('temporal_presence_flicker','跨期跳变↓','false_positive_rate')]:
            final_rows.append([label,number(ref['sn7/'+key][metric]),number(last['sn7/'+key][metric])])
        body+=table(['指标','保留父模型','5000步候选'],final_rows)
        body+='<p>拆除命中98.39%来自单一区域，尚无独立城市泛化证据。下方为历史对照过程，不能混作最终模型跨数据集成绩。</p></div>'
    rows=[]
    baseline=read(WORK/'temporal_learnability_20261127_v1/PROBABILITY_BASELINE.json')
    for source,label in [('second','SECOND：固定24条验证记录'),('sn7','SN7：全部内部验证')]:
        if baseline:
            rows.append([label,'保留父模型','—','—',number(baseline[source+'/new']['threshold_05']['f1']),number(baseline[source+'/dem']['threshold_05']['f1']),'旧模型对照'])
        configs=[('temporal_learnability_20261127_v1',32),('temporal_second_diversity_20261128_v1',256)] if source=='second' else [('temporal_learnability_20261127_v1',32),('temporal_sn7_diversity_20261128_v1',256)]
        for folder,size in configs:
            for arm,arm_label in [('head','新方向头'),('decoder','新头＋私有解码器')]:
                result=read(WORK/folder/source/arm/'RESULTS.json')
                if result:
                    v=result['final']['validation_monitor']
                    rows.append([label,arm_label,str(size),str(result['updates']),number(v[source+'/new']['threshold_05']['f1']),number(v[source+'/dem']['threshold_05']['f1']),'已完成；未晋升'])
                elif size==256 and source=='sn7':
                    run_state=read(WORK/folder/'STATUS.json')
                    rows.append([label,arm_label,str(size),'—','—','—','运行记录存在，结果未完成' if run_state else '已准备，结果未完成'])
    body+='<h2>固定开发监测对照</h2><p>同一来源内比较相同验证范围。表中均为最后完整训练结果，不把随机初始化第0步当旧模型。</p>'
    body+=table(['验证范围','方案','训练窗数','更新次数','新建F1','拆除F1','状态'],rows)
    body+='<h2>完整开发验证</h2>'
    full=WORK/'temporal_second_diversity_fullval_20261128_v1'
    parent=read(full/'parent.json');candidate=read(full/'candidate.json');state=read(full/'STATUS.json')
    if state:
        body+='<p>最近运行记录：'+html.escape(str(state.get('stage')))+' / '+html.escape(str(state.get('model','')))+'；批次 '+str(state.get('batches','—'))+'/'+str(state.get('total_batches','—'))+'。</p>'
    rows=[]
    for task,label,metric in [('second/new','SECOND新建','f1'),('second/dem','SECOND拆除','f1'),('sn7/new','SN7新建','f1'),('sn7/dem','SN7拆除','f1'),('sn7/stable','SN7稳定建筑','f1'),('s2looking/cd','S2Looking二值变化','f1'),('bandon/cd','BANDON二值变化','f1'),('sn7/temporal_stable_missing','持续建筑漏判（越低越好）','false_positive_rate'),('sn7/temporal_presence_flicker','跨期跳变（越低越好）','false_positive_rate')]:
        values=[r['metrics'][task][metric] if r and r['complete'] else None for r in (parent,candidate)]
        rows.append([label,number(values[0]),number(values[1])])
    body+=table(['指标','匹配父模型完整结果','候选完整结果（未完成不填）'],rows)
    if parent and candidate and parent['complete'] and candidate['complete']:
        rows=[]
        for task,label in [('sn7/new','SN7新建'),('sn7/dem','SN7拆除'),('sn7/stable_event_false_alarm','SN7稳定建筑上的事件误报')]:
            old=parent['metrics'][task];new=candidate['metrics'][task]
            rows.append([label,str(old['fp']),str(new['fp']),f"{100*old['false_positive_rate']:.6f}%",f"{100*new['false_positive_rate']:.6f}%"])
        body+='<h2>完整验证的误报复核</h2><p>下表为像素计数，不是房屋对象数。候选SECOND新建和拆除F1基本持平，SN7误报增加；不晋升。选择函数通过容差不等于模型获得提升。</p>'
        body+=table(['范围','父模型误报像素','候选误报像素','父模型误报率','候选误报率'],rows)
    joint=WORK/'temporal_joint_state_20261128_v1'
    if joint.exists():
        body+='<h2>四状态监督与有序单期特征对照</h2><p>全部SN7内部验证，固定0.5概率阈值。两组均学习背景/新建/拆除/稳定建筑；原presence分支冻结。本表包含最近一次完整验证快照，中间结果不代表最终结果。两组损失与此前二分类实验不同。</p>'
        rows=[]
        def joint_row(label,updates,metrics,state):
            return [label,str(updates)]+[number(metrics['sn7/'+t]['f1']) for t in ('new','dem','stable')]+[str(metrics['sn7/stable_event_false_alarm']['fp']),state]
        parent_joint=read(joint/'PARENT.json')
        if parent_joint:rows.append(joint_row('保留父模型','—',parent_joint['metrics'],'基准回放完成'))
        for arm,label in [('change_only','仅变化特征'),('ordered_single','加入有序单期特征')]:
            result=read(joint/arm/'RESULTS.json');history=read(joint/arm/'history.json')
            latest=result['final'] if result else (history[-1] if history else None)
            if latest:
                rows.append(joint_row(label,latest['updates'],latest['validation']['metrics'],'已完成；未晋升' if result else '中间快照；尚未完成'))
            else:rows.append([label,'—','—','—','—','—','结果尚未写出'])
        body+=table(['方案','更新次数','新建F1','拆除F1','稳定建筑F1','稳定建筑事件误报像素','状态'],rows)
        reversal=WORK/'temporal_reversal_20261128_v1'
        if reversal.exists():
            body+='<h2>成对时序反转对照</h2><p>两组均为每次2个原始窗、4个视图。控制组重复原顺序，实验组配对前后反转并交换标签；模型、损失、权重和500次更新预算一致。中间快照不用于晋升。</p>'
            rows=[]
            if parent_joint:rows.append(joint_row('保留父模型','—',parent_joint['metrics'],'同一SN7验证基准'))
            for arm,label in [('repeat_control','重复原顺序'),('reverse_pairs','正反顺序配对')]:
                result=read(reversal/arm/'RESULTS.json');history=read(reversal/arm/'history.json')
                latest=result['final'] if result else (history[-1] if history else None)
                if latest:
                    rows.append(joint_row(label,latest['updates'],latest['validation']['metrics'],'已完成；未晋升' if result else '中间快照；尚未完成'))
                else:rows.append([label,'—','—','—','—','—','结果尚未写出'])
            body+=table(['方案','更新次数','新建F1','拆除F1','稳定建筑F1','稳定建筑事件误报像素','状态'],rows)
            body+='<p><a href="../temporal_reversal_20261128_v1/report/训练进度.html">成对时序反转训练进度</a></p>'
        continuation=WORK/'temporal_reversal_long_20261128_v1'
        if continuation.exists():
            body+='<h2>成对反转固定协议续训</h2><p>从500步恢复优化器、AMP和样本顺序，目标2500步；每250步记录全部SN7内部验证。所有检查点均保留，不将单项最佳视为整体晋升。</p>'
            rows=[]
            if parent_joint:rows.append(joint_row('保留父模型','—',parent_joint['metrics'],'验证基准'))
            initial=read(continuation/'INITIAL_REPLAY.json')
            if initial:rows.append(joint_row('恢复检查点',500,initial['validation']['metrics'],'与源结果一致'))
            history=read(continuation/'history.json') or []
            for row in history:rows.append(joint_row('续训检查点',row['updates'],row['validation']['metrics'],'已完成验证；未晋升'))
            body+=table(['方案','更新次数','新建F1','拆除F1','稳定建筑F1','稳定建筑事件误报像素','状态'],rows)
            body+='<p><a href="../temporal_reversal_long_20261128_v1/report/训练进度.html">续训当前进度</a></p>'
        lower=WORK/'temporal_reversal_low_lr_20261128_v1'
        if lower.exists():
            body+='<h2>学习率单变量对照</h2><p>两轮均从同一500步检查点恢复、使用相同样本顺序和2500步目标，仅学习率3e-4与1e-4不同。只列已完成的完整验证；中间结果不代表最终结论。</p>'
            low_history=read(lower/'history.json') or []
            high_by_step={row['updates']:row for row in (read(continuation/'history.json') or [])}
            rows=[]
            for row in low_history:
                high=high_by_step.get(row['updates'])
                if high:rows.append(joint_row('lr=3e-4',row['updates'],high['validation']['metrics'],'已验证'))
                rows.append(joint_row('lr=1e-4',row['updates'],row['validation']['metrics'],'已验证；未晋升'))
            body+=table(['方案','更新次数','新建F1','拆除F1','稳定建筑F1','稳定建筑事件误报像素','状态'],rows)
            body+='<p><a href="../temporal_reversal_low_lr_20261128_v1/report/训练进度.html">低学习率续训进度</a></p>'
        expanded=WORK/'temporal_reversal_1024_20261128_v1'
        if expanded.exists():
            body+='<h2>训练池256至1024窗对照</h2><p>相同500步起点、1e-4学习率和损失权重；扩池后使用新的确定性样本序列。32个TRAIN区域各32条唯一记录，原256裁剪保留；54个拆除目标因有效记录不足回退稳定窗口，不能称严格类别均衡。</p>'
            small_by_step={row['updates']:row for row in (read(lower/'history.json') or [])}
            rows=[]
            for row in (read(expanded/'history.json') or []):
                small=small_by_step.get(row['updates'])
                if small:rows.append(joint_row('256窗',row['updates'],small['validation']['metrics'],'已验证'))
                rows.append(joint_row('1024窗',row['updates'],row['validation']['metrics'],'已验证；未晋升'))
            body+=table(['训练池','更新次数','新建F1','拆除F1','稳定建筑F1','稳定建筑事件误报像素','状态'],rows)
            body+='<p><a href="../temporal_reversal_1024_20261128_v1/report/训练进度.html">扩池训练进度</a></p>'
        presence=WORK/'temporal_presence_features_20261128_v1'
        if presence.exists():
            body+='<h2>单期建筑特征可学习性对照</h2><p>同一500步四状态头、1024窗和新优化器；两组均监督建筑存在，仅私有单期FPN是否可训练不同。原模型冻结。稳定建筑四状态F1与持续建筑链错误分开报告。</p>'
            entries=[]
            baseline_presence=read(presence/'PARENT.json')
            if baseline_presence:entries.append(('保留父模型','—',baseline_presence['metrics'],'基准'))
            for arm,label in [('frozen_fpn','冻结单期特征'),('trainable_fpn','可训练单期特征')]:
                result=read(presence/arm/'RESULTS.json');history=read(presence/arm/'history.json') or []
                for row in history:
                    state='终点；未晋升' if result and row['updates']==result['updates'] else '完整验证快照'
                    entries.append((label,row['updates'],row['validation']['metrics'],state))
            body+=table(['方案','本轮更新','新建F1','拆除F1','稳定建筑F1','稳定建筑事件误报像素','状态'],[joint_row(*entry) for entry in entries])
            rows=[]
            for label,updates,metrics,state in entries:
                rows.append([label,str(updates),number(metrics['sn7/presence1']['f1']),number(metrics['sn7/presence2']['f1']),number(metrics['sn7/temporal_presence_flicker']['false_positive_rate']),number(metrics['sn7/temporal_stable_missing']['false_positive_rate'])])
            body+=table(['方案','本轮更新','前期建筑存在F1','后期建筑存在F1','持续建筑跨期跳变↓','持续建筑漏判↓'],rows)
            body+='<p><a href="../temporal_presence_features_20261128_v1/report/训练进度.html">单期特征训练进度</a></p>'
    native=WORK/'temporal_presence_native_mask_20261128_v1'
    if native.exists():
        body+='<h2>单期存在监督范围修正</h2><p>方向有效掩膜排除了TRAIN中68.41%的稳定建筑像素。仅将单期辅助监督改为原GT已知0/1范围，四状态损失与旧验证口径保持；是否有效须看本组结果，不预先归因全部误差。</p>'
        rows=[]
        control={v['updates']:v for v in (read(presence/'trainable_fpn/history.json') or [])}
        for v in (read(native/'trainable_fpn/history.json') or []):
            for label,row in [('原监督',control.get(v['updates'])),('已知标签监督',v)]:
                if row:
                    metrics=row['validation']['metrics']
                    rows.append([label,str(row['updates'])]+[number(metrics['sn7/'+k]['f1']) for k in ('new','dem','stable')]+[number(metrics['sn7/temporal_stable_missing']['false_positive_rate'])])
        body+=table(['方案','更新次数','新建F1','拆除F1','稳定F1','持续建筑漏判↓'],rows)
        body+='<p><a href="../temporal_presence_native_mask_20261128_v1/report/训练进度.html">监督范围修正训练进度</a></p>'
    regions=read(WORK/'temporal_presence_regions_20261128_v1/RESULTS.json')
    if regions:
        body+='<h2>完整建筑范围复核</h2><p>原指标精确复现。完整已知标签范围与历史方向有效区分开报告，不替换旧验收口径。</p>'
        rows=[]
        for label,metrics in regions['metrics'].items():
            rows.append([label]+[number(metrics[k]['f1']) for k in ('presence1/native','presence2/native')]+[number(metrics['stable/direction_excluded']['recall'])])
        body+=table(['方案','前期存在完整F1','后期存在完整F1','stable排除区召回'],rows)
    stable_native=WORK/'temporal_native_stable_20261128_v1'
    if stable_native.exists():
        body+='<h2>原stable标签直接监督对照</h2><p>保留已知presence监督，仅加入0.5倍原sv范围stable BCE+Dice；同初始化/训练池/学习率和1000次更新，不强行赋予歧义区新建或拆除标签。</p>'
        rows=[]
        control={v['updates']:v for v in (read(native/'trainable_fpn/history.json') or [])}
        for v in (read(stable_native/'trainable_fpn/history.json') or []):
            for label,row in [('已知presence监督',control.get(v['updates'])),('加入stable监督',v)]:
                if row:
                    metrics=row['validation']['metrics']
                    rows.append([label,str(row['updates'])]+[number(metrics['sn7/'+k]['f1']) for k in ('new','dem','stable')]+[number(metrics['sn7/temporal_stable_missing']['false_positive_rate'])])
        body+=table(['方案','更新次数','新建F1','拆除F1','稳定F1','持续建筑漏判↓'],rows)
        body+='<p><a href="../temporal_native_stable_20261128_v1/report/训练进度.html">stable监督训练进度</a></p>'
    brightness=WORK/'temporal_brightness_20261128_v1'
    if brightness.exists():
        body+='<h2>固定亮度增强对照</h2><p>256 TRAIN窗同图诊断中，第二期增亮20%导致候选875个新建误报像素、父模型0。此次仅改变训练第二期亮度，保留stable/存在/方向损失及验证原图。合成诊断不能代替真实时序评价。</p>'
        rows=[]
        control={v['updates']:v for v in (read(stable_native/'trainable_fpn/history.json') or [])}
        for v in (read(brightness/'trainable_fpn/history.json') or []):
            for label,row in [('无亮度增强',control.get(v['updates'])),('固定亮度增强',v)]:
                if row:
                    metrics=row['validation']['metrics']
                    rows.append([label,str(row['updates'])]+[number(metrics['sn7/'+k]['f1']) for k in ('new','dem','stable')]+[number(metrics['sn7/temporal_stable_missing']['false_positive_rate'])])
        body+=table(['方案','更新次数','新建F1','拆除F1','稳定F1','持续建筑漏判↓'],rows)
        body+='<p><a href="../temporal_brightness_20261128_v1/report/训练进度.html">亮度增强训练进度</a> · <a href="../temporal_native_stable_review_20261128_v1/review.html">上一轮同图错误复核</a></p>'
    long_brightness=WORK/'temporal_brightness_long_20261128_v1'
    if long_brightness.exists():
        body+='<h2>修正监督与亮度增强组合续训</h2><p>从1000步完整恢复至5000步，固定学习率/样本顺序/损失；每250步完整验证并保留权重。TRAIN增亮压力测试误报875→57，但真实时序尚未整体合格。</p>'
        entries=[]
        initial=read(long_brightness/'INITIAL_REPLAY.json')
        if initial:entries.append(('恢复1000步',1000,initial['validation']['metrics'],'源计数一致'))
        for row in (read(long_brightness/'history.json') or []):entries.append(('固定续训',row['updates'],row['validation']['metrics'],'完整验证；未晋升'))
        body+=table(['方案','累计更新','新建F1','拆除F1','稳定F1','稳定事件误报像素','状态'],[joint_row(*v) for v in entries])
        body+='<p><a href="../temporal_brightness_long_20261128_v1/report/训练进度.html">5000步续训进度</a></p>'
        curve_receipt=read(long_brightness/'report/CURVE_RECEIPT.json')
        if curve_receipt:
            body+='<p>学习曲线快照截至'+str(max(curve_receipt['steps']))+'步；各图纵轴范围不同，右下图为误报像素对数轴。灰色为训练，绿色为内部验证，橙色虚线为保留父模型。</p><a href="../temporal_brightness_long_20261128_v1/report/learning_curves.svg"><img alt="固定续训的已完成检查点学习曲线" style="width:100%;max-width:1300px" src="../temporal_brightness_long_20261128_v1/report/learning_curves.png"></a>'
        aoi_progress=read(long_brightness/'AOI_PROGRESS.json')
        if aoi_progress:
            latest=aoi_progress['rows'][-1]
            body+='<h3>最新已汇总检查点的区域差异（'+str(latest['updates'])+'步）</h3><p>同一组5个内部验证区域，反复使用，仅作描述性诊断。总体TP集中在少数区域不代表普遍泛化；宏平均不替换原总体指标。</p>'
            rows=[]
            for task,label in [('new','新建'),('dem','拆除'),('stable','稳定')]:
                item=latest['by_task'][task]
                rows.append([label,str(item['regions_with_tp'])+'/'+str(item['regions_with_gt']),number(item['max_region_share_of_tp']),number(item['macro_f1_supported'])])
            body+=table(['任务','有TP区域/有GT区域','最大单一区域占TP比例','支持区域宏平均F1'],rows)
    body+='<h2>已得到的诊断证据</h2><div class="card"><ul><li>32窗SECOND解码器训练拟合很高，但验证没有同步改善；256窗的局部监测收益没有在完整验证中转化为整体收益。</li><li>SN7逐月近景显示施工转为完整屋顶、屋顶消失后的变化；早期缩略图的错标怀疑没有获得支持，GT保持不变。</li><li>256窗SN7存在转移诊断召回较高，但精确率仅约6–7%，不能直接替代事件方向头。</li><li>8个固定TRAIN窗同图输入未报事件；这是小范围检查，不代表全局稳健性认证。</li></ul></div>'
    links=[('完整验证进度记录',full/'report/训练进度.html'),('SN7多区域训练进度',WORK/'temporal_sn7_diversity_20261128_v1/report/训练进度.html'),('SECOND256窗训练记录',WORK/'temporal_second_diversity_20261128_v1/report/训练进度.html'),('SN7逐月近景图',WORK/'temporal_sn7_review_20261127_v1/monthly_review.html'),('原始失败案例图',WORK/'temporal_sn7_review_20261127_v1/review.html')]
    body+='<h2>证据入口</h2><ul>'+''.join('<li><a href="'+html.escape(os.path.relpath(path,OUT).replace('\\','/'))+'">'+label+'</a></li>' for label,path in links if path.exists())+'</ul>'
    if (joint/'report/训练进度.html').exists():
        body+='<p><a href="../temporal_joint_state_20261128_v1/report/训练进度.html">四状态训练当前进度</a></p>'
    body+='<p>本页是带生成时间的快照。实时运行请查看上方进度链接；阈值固定0.5，生产权重保持。</p></html>'
    (OUT/'实验总览.html').write_text(body,encoding='utf8')
    (OUT/'REPORT_RECEIPT.json').write_text(json.dumps(dict(generated=created,parent_full_complete=bool(parent and parent['complete']),candidate_full_complete=bool(candidate and candidate['complete']),production_promoted=False),indent=2),encoding='utf8')


if __name__=='__main__':main()
