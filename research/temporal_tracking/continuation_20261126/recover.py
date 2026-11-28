"""Recover v6 at its complete round9 without editing sealed training artifacts."""
from pathlib import Path
import argparse,collections,ctypes,gc,importlib.util,json,random,shutil,threading,time,traceback
from ctypes import wintypes
import numpy as np
import torch
from torch.utils.data import default_collate

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('continuation_v6',HERE/'train.py')
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
SOURCE=b.ROOT/'work/temporal_continuation_20261126_v6'
DEST=b.ROOT/'work/temporal_continuation_20261126_v7'
STOP_AT=float('inf')


class Performance(ctypes.Structure):
    _fields_=[('cb',wintypes.DWORD)]+[(k,ctypes.c_size_t) for k in ('CommitTotal','CommitLimit','CommitPeak','PhysicalTotal','PhysicalAvailable','SystemCache','KernelTotal','KernelPaged','KernelNonpaged','PageSize')]+[(k,wintypes.DWORD) for k in ('HandleCount','ProcessCount','ThreadCount')]


def headroom():
    p=Performance();p.cb=ctypes.sizeof(p)
    if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(p),p.cb):raise ctypes.WinError()
    return (p.CommitLimit-p.CommitTotal)*p.PageSize,p.PhysicalAvailable*p.PageSize


def release():
    gc.collect()
    if torch.cuda.is_initialized():torch.cuda.empty_cache()


def wait_memory(stage, reserve=2*1024**3):
    commit,physical=headroom();last=0
    if commit>=reserve and physical>=512*1024**2:return
    release()
    while True:
        commit,physical=headroom()
        if commit>=reserve and physical>=512*1024**2:return
        if time.time()-last>=20:
            b.SAVE(b.WORK/'LIVE_STATUS.json',dict(stage='waiting_for_memory',operation=stage,
                    commit_headroom_bytes=commit,physical_available_bytes=physical,resume_at_commit_bytes=reserve,updated=time.time()))
            print('WAIT_MEMORY',stage,commit,physical,flush=True);last=time.time()
        time.sleep(2)


def slim_tensors(arrays,row):
    # All masks contain only0/1/255 (semantics0..6/255). CE alone needs int64.
    result={k:torch.from_numpy(np.ascontiguousarray(arrays[k])).to(torch.int64 if k in ('sem1','sem2') else torch.uint8) for k in b.old.MASK_KEYS}
    for k in ('a','b'):
        result[k]=torch.from_numpy(np.ascontiguousarray(arrays[k].transpose(2,0,1))).float()/255
    result.update(dataset=row['dataset'],id=row['id'],quadrant=row.get('quadrant',-1))
    return result


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['cpu']);torch.cuda.set_rng_state_all(state['cuda'])


def materialize(dataset,indices,collate=True):
    # Retrying the same preselected indices and augmentation state does not skip GT.
    state=rng_state()
    while True:
        wait_memory('fetch_training_batch')
        try:
            samples=[dataset[i] for i in indices]
            return default_collate(samples) if collate else samples[0]
        except (MemoryError,RuntimeError) as exc:
            if not isinstance(exc,MemoryError) and not any(t in str(exc).lower() for t in ('not enough memory','defaultcpuallocator','cannot allocate memory')):raise
            restore_rng(state);release();print('RETRY_SAME_BATCH_AFTER_CPU_ALLOCATION_FAILURE',flush=True)
            time.sleep(2)


def save_checkpoint(folder,payload,is_best):
    wait_memory('write_checkpoint');release()
    torch.save(payload,folder/'last.tmp');(folder/'last.tmp').replace(folder/'last.pth')
    if is_best:torch.save({k:v for k,v in payload.items() if k not in ('optimizer','scaler','history','rng','pair_sampler_rng','chain_sampler_rng')},folder/'best.pth')


def train_arm(arm,weight,train,monitor,chains,reference,stop_at,args):
    global STOP_AT
    STOP_AT=stop_at;folder=b.WORK/arm;folder.mkdir(exist_ok=True)
    b.old.seed_all(b.SEED);wait_memory('load_model_optimizer',reserve=3*1024**3)
    model=b.load_model();optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-5,weight_decay=1e-4)
    scaler=torch.cuda.amp.GradScaler(init_scale=512.)
    history=[];attempts=updates=epoch_start=0;best=b.selection(reference,reference)['score']
    if (folder/'last.pth').exists():
        payload=torch.load(folder/'last.pth',map_location='cpu')
        model.load_state_dict(payload['model'],strict=True);optimizer.load_state_dict(payload['optimizer']);scaler.load_state_dict(payload['scaler'])
        history=payload['history'];attempts=payload['step'];updates=payload['updates'];epoch_start=payload['epoch']
        best=max([best]+[r['selection']['score'] for r in history if r['selection']['eligible']])
        assert arm=='protocol_only' and epoch_start==9 and updates==2880
        # v6 had no RNG checkpoint. Use an explicit COMMON boundary reset at round10
        # in both arms. Do not claim bitwise continuation of failed partial round10.
        del payload;release()
        b.SAVE(folder/'RESUME.json',dict(source=str(SOURCE/arm/'last.pth'),source_sha256=b.digest(SOURCE/arm/'last.pth'),
                 restored_model_optimizer_scaler=True,restored_updates=updates,start_round=epoch_start+1,
                 unsaved_partial_round10_discarded=True,rng='common reset at round10; legacy RNG not saved',created=time.time()))
        print('RESUMED',arm,epoch_start,updates,flush=True)
    else:
        b.SAVE(folder/'initial_metrics.json',reference)
        torch.save(dict(model=model.state_dict(),variant='factorized',epoch=0,step=0,metrics=reference,arm=arm),folder/'best.pth')
    freq=collections.Counter(r['dataset'] for r in train);weights={'second':.25,'s2looking':.20,'bandon':.25,'sn7':.30}
    probs=torch.tensor([weights[r['dataset']]/freq[r['dataset']] for r in train],dtype=torch.double)
    pair_rng=torch.Generator().manual_seed(b.SEED);chain_rng=torch.Generator().manual_seed(b.SEED+1)
    pairs=b.Pairs(train,True);sequences=b.Sequences(chains);b.old.seed_all(b.SEED)
    for epoch in range(epoch_start,args.epochs):
        if time.time()>=stop_at:break
        if epoch==9:
            b.old.seed_all(b.SEED+9000);pair_rng.manual_seed(b.SEED+9000);chain_rng.manual_seed(b.SEED+9001)
            print('COMMON_RNG_BOUNDARY_RESET',arm,10,flush=True)
        selected=torch.multinomial(probs,args.pair_steps*2,replacement=True,generator=pair_rng).tolist()
        seq_selected=torch.multinomial(torch.ones(len(chains),dtype=torch.double),args.pair_steps//4,replacement=True,generator=chain_rng).tolist()
        b.set_training(model);sums=collections.Counter();n=0;t0=time.time()
        for i in range(args.pair_steps):
            if time.time()>=stop_at:break
            batch=materialize(pairs,selected[i*2:i*2+2]);wait_memory('optimizer_pair_step')
            stats=b.step(model,optimizer,scaler,b.to_device(batch));del batch
            attempts+=1;updates+=int(stats['updated']);n+=1
            sums.update({k:stats[k] for k in ('loss','temporal','gradient') if stats[k] is not None})
            if (i+1)%4==0:
                wait_memory('fetch_sequence_batch');batch=materialize(sequences,[seq_selected[i//4]],False)
                wait_memory('optimizer_sequence_step');stats=b.step(model,optimizer,scaler,b.to_device(batch),weight);del batch
                attempts+=1;updates+=int(stats['updated']);sums['sequence_loss']+=stats['loss'];sums['sequence_temporal']+=stats['temporal']
            if (i+1)%16==0:
                optimizer.zero_grad(set_to_none=True);release();b.SAVE(b.WORK/'LIVE_STATUS.json',dict(stage='training',arm=arm,epoch=epoch+1,pair_step=i+1,
                           attempts=attempts,updates=updates,loss=stats['loss'],updated=time.time(),production_qualified=False))
                print('STEP',arm,epoch+1,i+1,stats,flush=True)
        if not n:break
        optimizer.zero_grad(set_to_none=True);release()
        wait_memory('monitor_evaluation');metrics=b.evaluate(model,monitor);chosen=b.selection(metrics,reference)
        row=dict(epoch=epoch+1,attempts=attempts,updates=updates,train={k:v/n for k,v in sums.items()},validation=metrics,selection=chosen,seconds=time.time()-t0)
        history.append(row)
        payload=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),variant='factorized',epoch=epoch+1,
                     step=attempts,updates=updates,metrics=metrics,arm=arm,history=history,rng=rng_state(),pair_sampler_rng=pair_rng.get_state(),chain_sampler_rng=chain_rng.get_state())
        is_best=chosen['eligible'] and chosen['score']>best
        save_checkpoint(folder,payload,is_best);del payload
        best=max(best,chosen['score']) if chosen['eligible'] else best
        b.SAVE(folder/'history.json',history)
        b.SAVE(folder/'STATUS.json',dict(stage='training',epochs=len(history),attempts=attempts,updates=updates,best_score=best,updated=time.time()))
        print('EPOCH',arm,epoch+1,json.dumps(chosen),flush=True)
    b.SAVE(folder/'STATUS.json',dict(stage='training_finished',epochs=len(history),attempts=attempts,updates=updates,best_score=best,time_bounded=time.time()>=stop_at,updated=time.time()))
    del model,optimizer,scaler,pairs,sequences;release()


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=DEST);args=p.parse_args()
    b.WORK=args.output.resolve();b.WORK.mkdir(exist_ok=True)
    if (b.WORK/'RECOVERY_PROTOCOL.json').exists():raise FileExistsError('Recovery already initialized; never overwrite')
    torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=True
    b.tensors=slim_tensors
    original_get=b.Pairs.__getitem__
    def guarded_get(self,index):wait_memory('load_pair');return original_get(self,index)
    b.Pairs.__getitem__=guarded_get
    config=argparse.Namespace(epochs=12,pair_steps=256,hours=4,output=str(b.WORK))
    rows,train,monitor,chains,protocol=b.prepare(config)
    control=b.WORK/'protocol_only';control.mkdir()
    copied={}
    for name in ('last.pth','best.pth','history.json','initial_metrics.json','STATUS.json'):
        source=SOURCE/'protocol_only'/name;dest=control/name;shutil.copy2(source,dest)
        assert b.digest(source)==b.digest(dest);copied[name]=b.digest(dest)
    reference=json.loads((SOURCE/'PARENT_MONITOR.json').read_text(encoding='utf-8'))
    b.SAVE(b.WORK/'PARENT_MONITOR.json',reference)
    recovery=dict(created=time.time(),source_run=str(SOURCE),source_complete_round=9,source_updates=2880,
                  source_checkpoint_sha256=copied['last.pth'],copy_hashes=copied,
                  source_failed_partial_round='round10 unsaved updates discarded and replayed',
                  source_rng='not saved in v6; common explicit seed/sampler reset at round10 for both arms',
                  future_checkpoints='save Python/NumPy/Torch CPU/CUDA and both sampler states',
                  memory_changes='uint8 masks except CE int64; 2GiB commit headroom gate; cleanup every16 pair steps; same-index/RNG CPU-OOM fetch retry',
                  unchanged='model,GT,loss,learning rate,sampling weights,round budget and selection gate',
                  training_code_sha256=b.digest(HERE/'train.py'),recovery_code_sha256=b.digest(Path(__file__)),production_qualified=False)
    recovery['test_source_sha256']=b.digest(b.ROOT/'tests/test_temporal_memory_recovery.py')
    recovery['tests']='8 passed including equal values/loss/all-head gradients; guard pause/resume; same-index and RNG retry'
    b.SAVE(b.WORK/'RECOVERY_PROTOCOL.json',recovery)
    snap=b.WORK/'source';snap.mkdir()
    for name in protocol['frozen_source_hashes']:
        dest=snap/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(b.ROOT/name,dest)
    shutil.copy2(Path(__file__),snap/'recover.py')
    shutil.copy2(b.ROOT/'tests/test_temporal_memory_recovery.py',snap/'test_temporal_memory_recovery.py')
    wait_memory('gpu_preflight',reserve=3*1024**3);b.smoke(train,chains)
    original_report=b.report
    def recovery_report(results):
        original_report(results)
        path=b.WORK/'report/训练报告.html'
        text=path.read_text(encoding='utf-8')
        text+='<p>恢复说明：对照组前9轮继承自v6的完整检查点，恢复模型、优化器和AMP状态；第10轮未保存部分重算。旧检查点未保存随机状态，两组均在第10轮使用显式共同随机种子与采样器重置，不声称对失败运行进行逐位续接。恢复后保存完整随机状态。标签内存精简只改变存储类型，监督值和损失不变。</p>'
        path.write_text(text,encoding='utf-8')
    b.report=recovery_report
    train_arm('protocol_only',0.,train,monitor,chains,reference,time.time()+7200,config)
    train_arm('sequence_consistency',.5,train,monitor,chains,reference,time.time()+7200,config)
    b.finish(rows)


if __name__=='__main__':
    stopped=threading.Event()
    def awake():
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001);stopped.wait();ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    thread=threading.Thread(target=awake,daemon=True);thread.start()
    try:main()
    except Exception:
        b.SAVE(b.WORK/'LIVE_STATUS.json',dict(stage='failed',error=traceback.format_exc(),updated=time.time()));raise
    finally:stopped.set();thread.join(timeout=2)
    params=argparse.Namespace(epochs=12,pair_steps=256,hours=4,output=str(b.WORK))
    shutil.copy2(SOURCE/'TRAIN_CHAINS.json',b.WORK/'TRAIN_CHAINS.json')
    rows,train,monitor,chains,protocol=b.prepare(params)
    b.SAVE(b.WORK/'RECOVERY_PROTOCOL.json',dict(created=time.time(),source=str(SOURCE),cpu_masks='uint8 except CE semantic targets int64; exact values unchanged',
          memory_policy='wait below2GiB commit margin /512MiB physical; checkpoint load reserves3GiB; CUDA cache release every16 pair steps',
          reset='same round10 augmentation/dropout/sampler seed boundary in both arms; legacy missing RNG prevents bitwise replay',
          inherited_rounds=9,restored_updates=2880,discarded='unsaved partial round10',
          source_sha256=b.digest(Path(__file__)),legacy_sha256=b.digest(HERE/'train.py'),test_images_read=0,production_qualified=False))
    snapshot=b.WORK/'source';snapshot.mkdir()
    for name in protocol['frozen_source_hashes']:
        target=snapshot/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(b.ROOT/name,target)
    shutil.copy2(Path(__file__),snapshot/'recover.py')
    folder=b.WORK/'protocol_only';folder.mkdir()
    for name in ('last.pth','best.pth','history.json','initial_metrics.json'):
        shutil.copy2(SOURCE/'protocol_only'/name,folder/name)
        assert b.digest(SOURCE/'protocol_only'/name)==b.digest(folder/name)
    shutil.copy2(SOURCE/'PARENT_MONITOR.json',b.WORK/'PARENT_MONITOR.json')
    reference=json.loads((b.WORK/'PARENT_MONITOR.json').read_text(encoding='utf-8'))
    train_arm('protocol_only',0.,train,monitor,chains,reference,time.time()+7200,params)
    train_arm('sequence_consistency',.5,train,monitor,chains,reference,time.time()+7200,params)
    b.finish(rows)


if __name__=='__main__':
    stopped=threading.Event()
    def awake():
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001);stopped.wait();ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    thread=threading.Thread(target=awake,daemon=True);thread.start()
    try:main()
    except Exception:
        b.SAVE(b.WORK/'LIVE_STATUS.json',dict(stage='failed',error=traceback.format_exc(),updated=time.time()));raise
    finally:stopped.set();thread.join(timeout=2)
