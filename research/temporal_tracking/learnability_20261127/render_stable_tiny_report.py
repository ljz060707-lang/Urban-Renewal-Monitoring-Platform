# -*- coding: utf-8 -*-
"""Self-contained offline review page from verified experiment receipts."""
from html import escape
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'docs/validation/stable_tiny_20261129'


def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))


def main():
    audit=read('INDEPENDENT_AUDIT.json');tests=read('TESTS_FINAL.json');package=read('PACKAGE.json');rules=read('RULE_REPLAY.json')
    integration=read('INTEGRATION.json')
    assert all(x['complete'] for x in (audit,tests,package,rules,integration))
    rows=[]
    for arm,title in [('baseline','共同起点'),('native','原生结构 3000 步'),('detail','细节残差 3000 步'),('adaptive_bn','更新归一化统计 3000 步')]:
        a=audit['arms'][arm];m=a['validation']['metrics'];tiny=a['validation']['tiny_dem']
        values=[title,f"{100*m['presence1']['f1']:.2f}% / {100*m['presence2']['f1']:.2f}%",f"{100*m['stable']['f1']:.2f}%",
            f"{100*a['flicker_rate']:.2f}%",f"{100*a['persistent_missing_rate']:.2f}%",f"{tiny['tp']} / {tiny['pixels']}",
            f"{m['dem']['fp']:,}",f"{100*m['dem']['f1']:.3f}%"]
        rows.append('<tr>'+''.join('<td>'+escape(v)+'</td>' for v in values)+'</tr>')
    examples=[]
    names={'duplicate_epoch':'同日重复','insufficient_duration':'跨度不足','unknown_absence':'缺席质量未知','occluded_gap':'中间遮蔽',
        'latest_registration_issue':'最新期配准异常','unconfirmed_before':'前期证据不足','conflicting_epoch':'同日矛盾','gap_over_limit':'时间间隔过大',
        'confirmed_demolition':'完整拆除证据','confirmed_stable_building':'完整持续建筑证据'}
    for r in rules['cases']:
        examples.append('<tr>'+''.join('<td>'+escape(v)+'</td>' for v in [names[r['case']],r['before']['state'],r['after']['state']])+'</tr>')
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>stable与微小拆除专项更新 · 2026-11-29</title>
<style>body{{margin:0;background:#f3f5f7;color:#172a3a;font:16px/1.8 system-ui,"Microsoft YaHei",sans-serif}}main{{max-width:1250px;margin:auto;padding:30px}}h1{{font-size:30px}}h2{{margin-top:36px}}section{{background:white;padding:25px;margin:22px 0;border-radius:12px}}.tag{{background:#e8f0f7;padding:12px;border-left:5px solid #437da6}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:10px;border-bottom:1px solid #dce2e7;text-align:left}}th{{background:#edf2f6}}img{{max-width:100%;height:auto}}.scroll{{overflow-x:auto}}small,figcaption{{color:#516474}}a{{color:#195f97}}</style><main>
<h1>stable 与微小建筑拆除：本次更新验收</h1><p>2026-11-29 · 建筑识别 → 几何与可观测质量 → 跨期状态确认</p>

<p class="tag">已接入公共时序融合入口的改进是证据确认规则修复。训练结果在下方逐项列出；研究 presence 状态组合不代表原事件头或物理拆除准确率，正式权重未替换。</p>

<section><h2>1. 为什么此前训练难以解决</h2>
<p>原 stable 漏判像素中，94.46% 同时存在至少一期建筑漏检；微小拆除漏判中为88.15%。需要先修建筑存在证据，再判断跨期关系。这是错误重叠分析，不是因果证明。只做平滑会产生“始终漏掉建筑，因此看起来不跳变”的假稳定。</p>
<p>从32个TRAIN和5个验证AOI各抽1幅已用源影像，元数据计算的原生像元间距约3.0—4.8米，中位约4.1米。SN7并非亚米影像，这里的小片段不能直接代表亚米小建筑。此检查不证明位置精度，也未逐期检查全部影像；<a href="NATIVE_RESOLUTION.json">逐AOI元数据回执</a>保留了来源和哈希。</p>
<p>本轮同时发现融合规则中的可复现漏洞：重复日期被累计、缺席质量限制未生效、最短持续跨度没有用于stable、不可观测期被跳过后仍能连接成连续证据。</p>
</section>

<section><h2>2. 用固定训练样本验证是否能学会</h2>
<p>同样4个TRAIN窗口、各800次更新。原生结构的两期建筑F1为89.05%/89.03%，增加原分辨率RGB细节残差后为93.47%/93.69%。两组初始输出一致，原标签保持不变。图中只展示固定训练样本的拟合，不能解释为验证精度。</p>
<figure><img src="FIXED_TRAIN_FIT.png"><figcaption>图1：固定TRAIN窗口的学习曲线。95%为事先记录的诊断线，两组均未达到，未事后降低标准。</figcaption></figure></section>

<section><h2>3. 在完整内部验证上比较，而不是只看拟合图</h2>
<p>原1024个TRAIN窗口、同一6000次抽样、每组3000次更新。结构对照比较原生网络与细节残差；另一组只允许BN统计随TRAIN数据更新。全部896个内部验证窗口重新加载权重复算，阈值固定0.5，没有访问独立Test。各方案未获得跨城市资格。</p>

<div class="scroll"><table><tr><th>方案</th><th>两期建筑F1</th><th>组合stable F1</th><th>跳变率↓</th><th>持续漏判率↓</th><th>微小拆除命中像素↑</th><th>拆除误报像素↓</th><th>组合拆除F1</th></tr>{''.join(rows)}</table></div>
<p>“微小”指原方向有效掩膜内≤16像素的连通片段，总计849像素、240片段，不能换算成849栋建筑。表中stable和拆除由两期presence组合，只用于判断上游质量；不能与原stable/方向头成绩直接混用。</p>

<figure><img src="MATCHED_VALIDATION.png"><figcaption>图2：完整内部验证随训练变化。建筑识别、微小命中和误报必须一起看，不能只选某条曲线。</figcaption></figure>
<figure><img src="PERSISTENT_CHAINS.png"><figcaption>图3：36个GT持续建筑序列组。跳变降低但持续漏判上升，仍判定为退化；数据月份不是精确采集日。</figcaption></figure></section>

<section><h2>4. 接入整体框架的实际修复</h2>
<p>公共 <code>temporal-fuse</code> 入口现已执行：真实独立日期计数；同日冲突保留未知；不可判读期中断证据；缺席使用可判读质量门槛；stable和已确认事件前后段均满足次数及时间跨度。缺少证据时保留候选或不确定。</p>
<p>确认的拆除记录最后存在日、首次缺席日和满足确认条件的日期，保留事件发生区间。低建筑分数本身不构成缺席证据。几何诊断仍由上游提供，未执行自动扭曲或重镶嵌。</p>
<div class="scroll"><table><tr><th>合成规则回放</th><th>旧引擎</th><th>修复后</th></tr>{''.join(examples)}</table></div><p>此表使用真实旧/新代码及合成输入验证逻辑，不是遥感场景识别实验。正确stable和完整拆除证据仍然保留。</p>
</section>

<section><h2>5. 验收与使用边界</h2>
<p>单期presence候选已注册为 <code>sn7_native_presence_detail_20261129</code>，可通过独立后端调用，无需旧训练脚本或父权重，也不在线下载。新后端全部896窗计数精确复现，未知像元保持NaN；不输出拆除、新建、可证缺席或物理身份。</p>
<p>原先证据不足的已确认状态会回退为候选或未知，最短跨度也会延后确认。这属于判断规则生效，不能直接折算成城市事件准确率提高。</p>
<p>相关代码回归：{tests['counts']['tests']}项通过，0失败、0错误、0跳过。保存权重后的完整验证、分AOI加总和持续序列统计均核对一致。原缓存{package['original_caches_verified']}项哈希复核通过，GT未修改。</p>
<p>建筑识别提供存在证据，治理模块提供几何与质量风险，时序模块确认或保留未知。规则修复进入公共入口；冻结城市路线及既有正式权重继续保留。独立区域验收、物理身份网络和微小拆除端到端达标不在本轮已验证结果中。</p>
<p><a href="INDEPENDENT_AUDIT.json">分区域与跨期审计</a> · <a href="MATCHED_STUDY.json">训练终点</a> · <a href="ADAPTIVE_BN.json">归一化对照</a> · <a href="RULE_REPLAY.json">规则回放</a> · <a href="TESTS_FINAL.json">代码测试</a> · <a href="PACKAGE.json">权重归档</a> · <a href="INTEGRATION.json">最终集成</a></p>
</section>

</main></html>'''
    (OUT/'训练验收报告.html').write_text(page,encoding='utf-8')


if __name__=='__main__':main()
