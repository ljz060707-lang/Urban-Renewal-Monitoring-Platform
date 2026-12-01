# 项目范围

## 当前系统入口（2026-12-02）

先读 [整体系统与生产说明](docs/SYSTEM_PRODUCTION.md) 和 [当前模块状态](docs/MODULE_STATUS.md)，再查历史继承。当前选择由 `configs/system/release.yaml` 固定，入口 `python run.py system`。城市案例、适配不得反向修改通用参数；生产路径不得从 work、research、归档或旧城市产出自动加载模型。退役清单见 `docs/validation/system_20261202/RETIREMENT.json`；禁止自动恢复失败启动脚本或按 best/latest 选权重。旧 xian_r5 共用接口为新核心兼容别名。

<!-- CODEGRAPH_START -->
## CodeGraph

本项目已有 `.codegraph/` 索引。定位和理解代码优先 `codegraph explore` / MCP `codegraph_explore`，传本仓库路径。排除项见 `codegraph.json`，修改后检查同步。没有索引的其他项目用普通搜索。
<!-- CODEGRAPH_END -->

需要追溯历史时再读 [工作区继承与模型迭代基线](docs/WORKSPACE_INHERITANCE.md)，并核对本地参数、权重和验证清单。当前代码根为本仓库，资产根为 `F:\亚米遥感系统`。继承配置、已训练权重、研究候选和正式资格分别记录；旧城市结果不代表整个模型。冻结资产不原地覆盖。

维护本仓库时，先查阅 [模型与城市应用范围](docs/MODEL_AND_CITY_SCOPE.md) 和 [模块状态](docs/MODULE_STATUS.md)。亚米遥感系统面向多城市。西安的代码路径、实验、评价和交付均按应用批次理解。通用模块、城市数据、城市产出和城市适配参数分别绑定。新增城市批次时保留实际观测日期、产出日期、来源、模型版本和适用状态。
