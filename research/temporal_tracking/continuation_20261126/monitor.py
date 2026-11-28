"""CPU-only HTML progress mirror; does not own or restart GPU jobs."""
from pathlib import Path
import argparse
import ctypes
from ctypes import wintypes
from datetime import datetime,timezone,timedelta
import html
import json
import time


def live(pid):
    api=ctypes.WinDLL('kernel32',use_last_error=True)
    api.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];api.OpenProcess.restype=wintypes.HANDLE
    api.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
    api.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=api.OpenProcess(0x1000,False,pid)
    if not handle:return False
    try:
        code=wintypes.DWORD()
        return bool(api.GetExitCodeProcess(handle,ctypes.byref(code))) and code.value==259
    finally:api.CloseHandle(handle)


def read(path,default):
    try:return json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError,json.JSONDecodeError):return default


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args()
    root=args.run;pid=int((root/'OWNER_PID.txt').read_text().strip())
    # Keep the live viewer on D: F-drive small writes may block for minutes.
    destination=root/'report'
    destination.mkdir(parents=True,exist_ok=True)
    labels={'preparing_train_sequences':'准备训练时间链','parent_monitor_evaluation':'测量父模型对照指标',
            'checking_matched_initialization':'核对同起点指标','training':'训练中','full_evaluation':'完整评价中',
            'complete':'训练、评价与归档完成','failed':'运行失败，请查看日志','waiting_for_memory':'内存不足，已暂停等待，可用后继续'}
    while True:
        status=read(root/'LIVE_STATUS.json',{});alive=live(pid)
        stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S UTC+8')
        stage=status.get('stage','unknown')
        title=labels.get(stage,stage) if alive or stage in ('complete','failed') else '进程已结束；尚无完成回执'
        if (destination/'训练报告.html').exists() and stage not in ('complete','failed'):
            title='训练与完整评价报告已生成，等待归档完成'
        body='<h1>时序检测续训进度</h1><p>更新时间：'+stamp+'</p><h2>'+title+'</h2>'
        body+='<p>实际运行目录：'+html.escape(str(root))+'</p>'
        body+='<p>本轮比较“修正监督协议”与“修正协议＋四个月持续建筑约束”。两组相同起点、学习率和样本预算；只在GT持续存在区域施加一致性约束。</p>'
        body+='<pre>'+html.escape(json.dumps(status,ensure_ascii=False,indent=2))+'</pre>'
        for arm in ('protocol_only','sequence_consistency'):
            history=read(root/arm/'history.json',[])
            body+='<h2>'+arm+'</h2><table><tr><th>轮次</th><th>真实更新</th><th>监测综合分</th><th>跳变率</th><th>持续建筑漏判率</th><th>符合门槛</th></tr>'
            for row in history:
                s=row['selection']
                body+=f"<tr><td>{row['epoch']}</td><td>{row['updates']}</td><td>{s['score']:.4f}</td><td>{s['flicker']:.2%}</td><td>{s['missing']:.2%}</td><td>{s['eligible']}</td></tr>"
            body+='</table>'
        body+='<p>以上是固定监测集的训练进度，不能代替完整评价。Test影像不读取；方向资格尚未认证；不会自动替换城市冻结模型。每组最多12轮、最多2小时训练，之后进行完整评价和归档。</p>'
        if (destination/'训练报告.html').exists():body+='<p><a href="训练报告.html">打开本轮最终训练报告</a></p>'
        markup='<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="30"><style>body{font:16px sans-serif;max-width:1100px;margin:35px auto;line-height:1.7}table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:8px}pre{white-space:pre-wrap;background:#f3f5f7;padding:15px}</style>'+body
        for out in (root/'report/训练进度.html',):
            temp=out.with_suffix('.tmp');temp.write_text(markup,encoding='utf-8');temp.replace(out)
        if stage in ('complete','failed') or not alive:break
        time.sleep(30)


if __name__=='__main__':main()
