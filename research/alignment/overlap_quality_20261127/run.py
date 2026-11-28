"""Read-only overlap/temporal pair quality receipt and diagnostic figure."""
from pathlib import Path
import argparse, hashlib, html, json
from xian_r5.alignment.ground_registration import match_tile_pair,_figure


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--moving',type=Path,required=True)
    p.add_argument('--pair-kind',choices=['unknown','same_epoch_overlap','temporal'],default='unknown')
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output.resolve()
    if out.exists():raise FileExistsError('Use a new output directory')
    out.mkdir(parents=True)
    paths=[args.reference.resolve(),args.moving.resolve()];before=[digest(f) for f in paths]
    result=match_tile_pair(*paths)
    result.update(pair_kind=args.pair_kind,input_sha256=before,
        interpretation='跨期影像包含真实变化和视角差异；不能当作同日镶嵌接边验收' if args.pair_kind=='temporal' else '需独立稳定地面控制和来源时间核验后才能验收',
        source_geometry='ORIGINAL_UNMODIFIED',analysis_geometry='CANDIDATE_ONLY_NOT_APPLIED',display_copy='DIAGNOSTIC_FIGURE_ONLY')
    _figure(*paths,result,out/'matches.png')
    result['input_hashes_unchanged']=before==[digest(f) for f in paths]
    assert result['input_hashes_unchanged']
    (out/'QUALITY.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    quality=result.get('overlap_quality',{})
    body='<meta charset="utf-8"><h1>重叠区几何质量诊断</h1><p>'+html.escape(result['interpretation'])+'</p><p>匀色、几何和羽化分别审查。匹配点未经地面语义核验；图中连线是对应关系，不是已验证的地面纠正量。</p>'
    if (out/'matches.png').exists():body+='<img src="matches.png" style="max-width:100%">'
    body+='<pre>'+html.escape(json.dumps(quality,ensure_ascii=False,indent=2))+'</pre><p>原始输入哈希复核通过；未扭曲影像或建筑轮廓。像素阈值是分析分辨率下的项目复核参数，不套用通用2像元验收。</p>'
    (out/'诊断报告.html').write_text(body,encoding='utf-8')
    print(json.dumps(dict(status=result['status'],pattern=quality.get('geometry_pattern'),output=str(out)),ensure_ascii=False))


if __name__=='__main__':main()
