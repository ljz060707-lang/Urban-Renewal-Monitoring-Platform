"""Repair presentation only; never train, select or recompute full evaluations."""
from pathlib import Path
import importlib.util,json,time,shutil
import torch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('sealed_run',HERE/'train.py')
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
b.WORK=b.ROOT/'work/temporal_continuation_20261126_v7'


def main():
    torch.set_num_threads(2);torch.backends.cudnn.enabled=False
    results={}
    for label in ('parent','protocol_only','sequence_consistency'):
        result=json.loads((b.WORK/(label+'_FULL_EVALUATION.json')).read_text(encoding='utf-8'))
        assert all(k in result for k in ('validation','evaluation','checkpoint','sha256'))
        assert b.digest(result['checkpoint'])==result['sha256']
        results[label]=result
    old_status=b.WORK/'LIVE_STATUS.json'
    shutil.copy2(old_status,b.WORK/'REPORT_FAILURE.json')
    b.SAVE(old_status,dict(stage='report_repair',updated=time.time()))
    original=b.tensors
    b.tensors=lambda a,r:{k:v for k,v in original(a,r).items() if isinstance(v,torch.Tensor)}
    b.gallery(results)
    b.report(results)
    out=b.WORK/'report/训练报告.html'
    text=out.read_text(encoding='utf-8')
    note='<p><strong>结果解释：</strong>协议修正组入选第2轮；多期一致性组没有通过预设退化门槛，表中该列为保留的父模型，并非其新权重成绩。留出观察组漏判减少，但跳变增加，尚未解决稳定性。此处是公开数据来源范围内的评价，不是城市独立精度。</p>'
    text=text.replace('<h1>',note+'<h1>',1)
    text+='<p>恢复训练说明：v6第9轮状态被继承；旧随机状态未保存，两组第10轮共同重置。报告生成错误已独立修复，未重跑训练或修改指标。</p>'
    out.write_text(text,encoding='utf-8')
    b.SAVE(b.WORK/'REPORT_REPAIR_RECEIPT.json',dict(status='report_and_gallery_generated',report_sha256=b.digest(out),
           evaluation_hashes={k:b.digest(b.WORK/(k+'_FULL_EVALUATION.json')) for k in results},
           selected_epochs={k:v['selected_epoch'] for k,v in results.items()},created=time.time()))
    b.SAVE(old_status,dict(stage='report_ready',report=str(out),archive_pending=True,updated=time.time()))


if __name__=='__main__':main()
