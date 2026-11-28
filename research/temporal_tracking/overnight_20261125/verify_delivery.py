"""Inspect actual report and checkpoint evidence; does not confer production approval."""
from pathlib import Path
import base64,hashlib,json,re,os,io,zipfile
import torch
from train import WORK,ROOT,StateModel

def verify_gt_denominators(evaluation,audit):
    for split,expected in audit['splits'].items():
        actual=evaluation[split]
        assert actual['windows']==expected['windows'],split
        metrics=actual['metrics']
        for task,counts in expected['metrics'].items():
            assert all(metrics[task][key]==value for key,value in counts.items()),(split,task)
        assert metrics['temporal_stable_groups']==expected['temporal_stable_groups'],split

def main():
    rows=json.loads((WORK/'manifest.json').read_text(encoding='utf-8'))
    protocol=json.loads((WORK/'PROTOCOL.json').read_text(encoding='utf-8'))
    denominators=json.loads((WORK/'SUPERVISION_DENOMINATOR_AUDIT.json').read_text(encoding='utf-8'))
    assert denominators['manifest_sha256']==hashlib.sha256((WORK/'manifest.json').read_bytes()).hexdigest()
    assert denominators['monitor_support_crosscheck']['status']=='matched_existing_monitor_metrics'
    assert denominators['temporal_denominator_crosscheck']['status']=='matched_evaluator_cohort_counts'
    assert denominators['bandon_validation_encoding_correction']['corrected_cd']['support']>0
    assert (WORK/'bandon_validation_correction/FULL_EVALUATION_DONE.json').is_file()
    source_crosscheck=json.loads((WORK/'bandon_validation_correction/SOURCE_CROSSCHECK.json').read_text(encoding='utf-8'))
    assert source_crosscheck['status']=='matched_independent_raw_cd_and_roof_labels' and source_crosscheck['windows']==20
    reduction_crosscheck=json.loads((WORK/'bandon_validation_correction/VECTORIZED_COUNT_CROSSCHECK.json').read_text(encoding='utf-8'))
    assert reduction_crosscheck['status']=='exactly_matched_frozen_evaluator_on_real_cpu_predictions' and reduction_crosscheck['windows']==20
    decode_crosscheck=json.loads((WORK/'bandon_validation_correction/DECODE_CACHE_CROSSCHECK.json').read_text(encoding='utf-8'))
    assert decode_crosscheck['status']=='exact_tensors_and_real_prediction_metrics_matched' and decode_crosscheck['windows']==20
    assert decode_crosscheck['ground_truth_and_rgb_tensors_equal'] and decode_crosscheck['full_metric_dict_equal']
    assert rows and protocol['test_image_reads']==0
    groups={}
    for row in rows:
        assert not any('/test/' in p.replace('\\','/').lower() for p in row['sources'])
        key=(row['dataset'],row['id'])
        assert key not in groups or groups[key]==row['split']
        groups[key]=row['split']
        if row['dataset']=='sn7':
            aoi=Path(row['sources'][0]).parents[1].name
            assert protocol['sn7_roles'][aoi]==row['split']
    report=WORK/'report';status=json.loads((report/'REPORT_STATUS.json').read_text())
    extended_done=WORK/'extended/EXTENSION_DONE.json'
    expected_evaluations=3+int(extended_done.exists())
    assert status['final'] and status['full_evaluations']==expected_evaluations
    numerics=json.loads((WORK/'OPTIMIZER_NUMERICS_AUDIT.json').read_text(encoding='utf-8'))
    assert numerics['status']=='verified_completed_run_numerics' and len(numerics['runs'])==expected_evaluations
    for item in numerics['runs']:
        folder=WORK/('extended/runs' if item['run'].startswith('extended_') else 'runs')/item['run'].removeprefix('extended_')
        assert hashlib.sha256((folder/'best.pth').read_bytes()).hexdigest()==item['selected_checkpoint_sha256']
        actual_status=json.loads((folder/'RUN_STATUS.json').read_text(encoding='utf-8'))
        assert item['iterations']==actual_status['step']
        assert item['actual_optimizer_updates']+item['amp_skipped_iterations']==item['iterations']
        assert item['best_and_last_model_tensors_finite'] and item['all_round_training_losses_finite']
    assert(report/'training_curves.png').stat().st_size>30000
    import numpy as np
    gallery=json.loads((report/'temporal_case/GALLERY_INDEX.json').read_text(encoding='utf-8'))
    assert len(gallery['models'])==expected_evaluations and len(gallery['source_months'])==4
    assert (report/gallery['image']).stat().st_size>10000
    selection=json.loads((report/'temporal_case/SELECTION.json').read_text(encoding='utf-8'))
    cohort=np.load(report/'temporal_case/persistent_gt.npy')
    masks=[]
    for item in selection['intervals']:
        q=item['quadrant'];y=(q//2)*256;x=(q%2)*256
        with np.load(item['row']['cache']) as z:
            masks.append((z['stable'][y:y+256,x:x+256]>0)&(z['sv'][y:y+256,x:x+256]>0))
    assert np.array_equal(cohort,np.logical_and.reduce(masks))
    assert int(cohort.sum())==selection['persistent_gt_pixels']>0
    for item in gallery['models']:
        assert item['persistent_gt_pixels']==int(cohort.sum()) and item['exact_frozen_temporal_count_crosscheck']
        assert item['source_months']==gallery['source_months']
        with np.load(report/'temporal_case'/(item['model']+'.npz')) as z:
            assert z['presence'].shape==(4,256,256) and np.isfinite(z['presence']).all()
            assert ((z['presence']>=0)&(z['presence']<=1)).all()
            pred=z['presence']>=.5
            missing=(~pred[:,cohort]).sum(axis=1)
            flips=int((pred[1:,cohort]!=pred[:-1,cohort]).sum())
            assert list(map(int,missing))==item['missing_pixels_by_date']
            assert abs(float(missing.sum()/(cohort.sum()*4))-item['missing_rate'])<1e-12
            assert abs(float(flips/(cohort.sum()*3))-item['flicker_rate'])<1e-12
    html_text=(report/'训练报告.html').read_text(encoding='utf-8')
    embedded=re.findall(r'src="data:image/png;base64,([^"]+)"',html_text)
    assert '<h1>' in html_text and '<table>' in html_text and len(embedded)>=3
    assert not re.findall(r'src="(?!data:)([^"]+\.png)"',html_text)
    assert all(base64.b64decode(s,validate=True).startswith(b'\x89PNG\r\n\x1a\n') for s in embedded)
    text=(report/'训练报告.md').read_text(encoding='utf-8')
    assert all(s in text for s in ('新建','拆除','stable','F1','案例','历史','误报'))
    checks=[];initial_hashes=set();manifest_hashes=set();training_code_hashes=set()
    for variant in ('baseline','factorized','factorized_scan'):
        folder=WORK/'runs'/variant
        execution=json.loads((folder/'EXECUTION.json').read_text(encoding='utf-8'))
        initialization=json.loads((folder/'INITIALIZATION.json').read_text(encoding='utf-8'))
        initial_hashes.add(initialization['sha256']);manifest_hashes.add(execution['manifest_sha256'])
        training_code_hashes.add(execution['source_sha256']['train.py'])
        history=json.loads((folder/'history.json').read_text(encoding='utf-8'))
        assert len(history)>=2 and history[-1]['step']>0
        p=folder/'best.pth';payload=torch.load(p,map_location='cpu')
        model=StateModel(variant);model.load_state_dict(payload['model'],strict=True)
        metrics=json.loads((folder/'FULL_EVALUATION.json').read_text(encoding='utf-8'))
        assert metrics['bandon_validation_encoding_corrected']['monitor_used_for_selection_unchanged']
        verify_gt_denominators(metrics,denominators)
        for split in ('validation','evaluation'):
            assert metrics[split]['windows']>0
            m=metrics[split]['metrics'];assert m['sn7/stable']['support']>0
            assert m['sn7/temporal_presence_flicker']['pixels']>0
        for case in metrics['cases']:
            assert(report/case['image']).stat().st_size>10000
        assert metrics['cases']
        checks.append(dict(variant=variant,epochs=len(history),steps=history[-1]['step'],checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),cases=len(metrics['cases'])))
        del model
    assert len(initial_hashes)==len(manifest_hashes)==len(training_code_hashes)==1
    assert hashlib.sha256(Path(__file__).with_name('train.py').read_bytes()).hexdigest()==next(iter(training_code_hashes))
    paired_initial=[json.loads((WORK/'runs'/v/'initial_metrics.json').read_text()) for v in ('factorized','factorized_scan')]
    assert paired_initial[0]==paired_initial[1]
    import shutil
    canonical_archive=Path('F:/亚米遥感系统/05_训练记录与模型/按模块管理/06_变化识别/TEMPORAL_20261125_OVERNIGHT')
    archive=Path(os.environ.get('TEMPORAL_DELIVERY_STAGE',str(canonical_archive)))
    archive.mkdir(parents=True,exist_ok=True)
    correction_root=WORK/'bandon_validation_correction'
    precopy=json.loads((WORK/'PREARCHIVE_BANDON_LABELS.json').read_text(encoding='utf-8'))
    assert precopy['status']=='corrected_label_bundle_verified' and precopy['files']==3232
    actual_labels=sorted((correction_root/'labels').glob('*.npz'))
    assert len(actual_labels)==len(precopy['files_sha256'])==3232
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==precopy['files_sha256'][p.name] for p in actual_labels)
    label_bytes=(correction_root/'labels_bundle.zip').read_bytes()
    assert hashlib.sha256(label_bytes).hexdigest()==precopy['bundle_sha256']
    with zipfile.ZipFile(io.BytesIO(label_bytes)) as labels:
        assert len(labels.namelist())==3232
        assert all(hashlib.sha256(labels.read('labels/'+name)).hexdigest()==value for name,value in precopy['files_sha256'].items())
    # Destination bytes were verified during pre-copy and are checked again by
    # postflight. Re-copy the changing diagnostics, retain immutable GT copies.
    shutil.copytree(correction_root,archive/'diagnostics/bandon_validation_correction',dirs_exist_ok=True,
                    ignore=lambda directory,names:['labels'] if Path(directory)==correction_root else [])
    direction=json.loads((WORK/'direction_order/DIRECTION_ORDER_AUDIT.json').read_text(encoding='utf-8'))
    assert direction['status']=='unqualified_mixed_source_order' and not direction['physical_event_direction_qualified']
    assert hashlib.sha256((WORK/'direction_order/S2Looking_paper.pdf').read_bytes()).hexdigest()==direction['paper_sha256']
    shutil.copytree(WORK/'direction_order',archive/'diagnostics/direction_order',dirs_exist_ok=True)
    for name in ('EXTENSION_PLAN.json','EXTENSION_STATUS.json','EXTENSION_INITIAL_METRIC_CHECK.json','SUPERVISION_DENOMINATOR_AUDIT.json','BANDON_PAIR_SPLIT_AUDIT.json','PREPARATION_RESUME_CACHE_HASHES.json','BASELINE_INFERENCE_CHECK.json','SCAN_LEARNING_CHECK.json','OPTIMIZER_NUMERICS_AUDIT.json'):
        if(WORK/name).exists():shutil.copy2(WORK/name,archive/name)
    source_files=sorted((ROOT/'src').rglob('*.py'))
    source_files += [ROOT/n for n in ('pyproject.toml','requirements.txt','environment.yml','environment.yaml') if (ROOT/n).is_file()]
    source_hashes={}
    for source in source_files:
        relative=source.relative_to(ROOT)
        destination=archive/'source_snapshot'/relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,destination)
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        assert hashlib.sha256(destination.read_bytes()).hexdigest()==digest
        source_hashes[relative.as_posix()]=digest
    extra=None
    if extended_done.exists():
        import shutil
        protocol=json.loads((WORK/'extended/EXTENSION_PROTOCOL.json').read_text(encoding='utf-8'))
        variant=protocol['variant'];folder=WORK/'extended/runs'/variant
        execution=json.loads((folder/'EXECUTION.json').read_text(encoding='utf-8'))
        assert execution['manifest_sha256']==next(iter(manifest_hashes))
        assert execution['source_sha256']['train.py']==next(iter(training_code_hashes))
        source=Path(protocol['source_checkpoint'])
        assert hashlib.sha256(source.read_bytes()).hexdigest()==protocol['source_checkpoint_sha256']
        source_weights=torch.load(source,map_location='cpu')['model']
        raw=torch.load(WORK/'extended/parent_model_state.pth',map_location='cpu')
        assert source_weights.keys()==raw.keys() and all(torch.equal(raw[k],source_weights[k]) for k in raw)
        payload=torch.load(folder/'best.pth',map_location='cpu');model=StateModel(variant);model.load_state_dict(payload['model'],strict=True)
        evaluation=json.loads((folder/'FULL_EVALUATION.json').read_text(encoding='utf-8'))
        assert evaluation['bandon_validation_encoding_corrected']['monitor_used_for_selection_unchanged']
        verify_gt_denominators(evaluation,denominators)
        for split in ('validation','evaluation'):
            assert evaluation[split]['windows']>0 and evaluation[split]['metrics']['sn7/stable']['support']>0
        assert evaluation['cases'] and evaluation['extra_budget']
        extra=dict(variant=variant,source_checkpoint_sha256=protocol['source_checkpoint_sha256'],checkpoint_sha256=hashlib.sha256((folder/'best.pth').read_bytes()).hexdigest(),extra_budget=True)
        # Existing controller copies the matched runs; archive this isolated continuation too.
        destination=archive/'extended'
        shutil.copytree(WORK/'extended',destination,dirs_exist_ok=True)
        shutil.copy2(WORK/'EXTENSION_PLAN.json',destination/'EXTENSION_PLAN.json')
        shutil.copy2(WORK/'EXTENSION_STATUS.json',destination/'EXTENSION_STATUS.json')
    comparisons=json.loads((report/'comparison/COMPARISON_INDEX.json').read_text(encoding='utf-8'))
    assert comparisons and all((report/r['image']).is_file() for r in comparisons)
    handoff=json.loads((report/'MODEL_HANDOFF.json').read_text(encoding='utf-8'))
    selected=Path(handoff['working_checkpoint'])
    assert selected.is_file() and not handoff['production_promotion']
    assert hashlib.sha256(selected.read_bytes()).hexdigest()==handoff['checkpoint_sha256']
    assert Path(handoff['archived_checkpoint'])==canonical_archive/selected.relative_to(WORK.resolve())
    assert handoff['variant'] in ('baseline','factorized','factorized_scan')
    assert handoff['directional_temporal_order_status']=='unqualified_mixed_source_order'
    assert handoff['directional_heads_are_source_protocol_scores']
    selected_evaluation=json.loads((selected.parent/'FULL_EVALUATION.json').read_text(encoding='utf-8'))
    assert all(handoff[k]==selected_evaluation[k] for k in ('checkpoint_epoch','checkpoint_step'))
    assert handoff['post_warmstart_selected_path_steps']==handoff['source_checkpoint_step']+handoff['checkpoint_step']
    bn_diagnostic=None
    bn_root=WORK/'bn_recalibration'
    if (bn_root/'PROTOCOL.json').exists():
        bn=json.loads((bn_root/'PROTOCOL.json').read_text(encoding='utf-8'))
        assert bn['status']=='screened' and not bn['eligible_for_gpu_confirmation']
        original=bn_root/'source_snapshot.pth';calibrated=Path(bn['checkpoint'])
        assert hashlib.sha256(original.read_bytes()).hexdigest()==bn['source_checkpoint_sha256']
        assert hashlib.sha256(calibrated.read_bytes()).hexdigest()==bn['checkpoint_sha256']
        before=torch.load(original,map_location='cpu')['model'];after=torch.load(calibrated,map_location='cpu')['model']
        assert before.keys()==after.keys()
        changed=[k for k in before if not torch.equal(before[k],after[k])]
        assert changed and all(k.endswith(('.running_mean','.running_var','.num_batches_tracked')) for k in changed)
        assert all(bool(torch.isfinite(value).all()) for value in after.values())
        assert bn['cpu_macro_gain']==bn['after_cpu_macro']-bn['before_cpu_macro'] and bn['cpu_macro_gain']<.01
        shutil.copytree(bn_root,archive/'diagnostics/bn_recalibration',dirs_exist_ok=True)
        bn_diagnostic=dict(status='excluded_by_predeclared_cpu_screen',before_cpu_macro=bn['before_cpu_macro'],
            after_cpu_macro=bn['after_cpu_macro'],gain=bn['cpu_macro_gain'],changed_bn_buffers=len(changed),
            learned_parameters_unchanged=True,full_evaluation_performed=False)
    receipt=dict(status='verified_research_delivery',production_promotion=False,checks=checks,
                 matched_initial_sha256=next(iter(initial_hashes)),matched_manifest_sha256=next(iter(manifest_hashes)),
                 matched_training_code_sha256=next(iter(training_code_hashes)),comparison_images=len(comparisons),
                 paired_factorized_scan_initial_metrics_equal=True,
                 extra_budget_continuation=extra,
                 standalone_embedded_images=len(embedded),
                  final_delivery_sources_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.iterdir()) if p.is_file() and p.suffix in ('.py','.md')},
                 final_project_source_snapshot_sha256=source_hashes,
                 full_gt_support_counts_verified=True,
                  completed_run_optimizer_numerics_verified=True,
                  bandon_full_validation_encoding_corrected=True,
                  gt_selected_four_date_presence_case_verified=True,
                  directional_temporal_order_status='unqualified_mixed_source_order',
                 bn_recalibration_diagnostic=bn_diagnostic,
                 report_sha256=hashlib.sha256((report/'训练报告.html').read_bytes()).hexdigest(),test_images_read=0)
    (WORK/'DELIVERY_VERIFICATION.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
