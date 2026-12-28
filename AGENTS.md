# Project 项目协作与实验工程规范（AGENTS.md）

本文件为本项目的最高工程与实验准则，Mac 本地端与远端服务器上的所有代码开发、测试、最小验证实验（MVP）与正式基准运行均须严格遵守。

## 一、协作与分步实施准则

1. 每次开始新功能或新实验步骤前，先用不超过三句话说明本步目标、具体动作与验收交付物，得到确认后再执行；普通问题直接回答。
2. 一次只推进一个边界清晰的小模块或单个实验子步骤，不一次性铺开整套系统或编写未经拆分的巨型脚本。
3. 每个步骤严格遵循“先明确验收判据 -> 编写模块化代码 -> 运行自动化单元测试与边界检查 -> 验证通过后提交并同步两端”的流程；前一步测试未通过前，不叠加下一步逻辑。
4. 优先复用 Python 标准库与成熟基础依赖（`numpy`、`scipy`、`pytest` 等），保持代码、配置与日志简洁直接，不引入无关抽象或未使用的脚手架。
5. 每步完成时如实简述实际改动、测试结果与未完成项，不把设计或接口搭建完成写成实验验证完成。

## 二、开发目录、远程仓库与三端同步

- Mac 本地目录：`/Users/fzy/Desktop/idea/idea1`，用于本地代码查看、编辑与版本核对。
- 远端服务器与目录：`nsccgz@amax` 上的 `/data/fzy/project`，用于单元测试、本地模型服务调用与实际性能评测运行。
- 本项目唯一指定代码托管仓库：`https://github.com/MaXiaoTiao1105/project.git`（仓库 `origin` 指向该仓库；允许使用同一仓库的 SSH 地址 `git@github.com:MaXiaoTiao1105/project.git` 进行认证，不更改全局 Git 配置）。
- 分支与同步规则：
  1. 每个新模块或新功能从包含前序已验收成果的最新提交创建独立的 `<功能模块>` 分支（例如 `algotune-baseline-scan`、`isolated-sandbox-profiler`、`merger-and-filters`）进行开发，不直接往 `main` 提交未经验证的修改，不强制覆盖（force push）远端历史；阶段验收并经用户最终确认后再合并 `main`。
  2. 每步代码先在远端 `nsccgz@amax:/data/fzy/project` 完成单元测试与实机验证，通过后提交当前 `<功能模块>` 分支并推送至 GitHub `origin`，随后将 Mac 本地 `/Users/fzy/Desktop/idea/idea1` 同步至同一分支与同一 commit hash，两端核对一致后方视为该步交付完成。
  3. 同步过程中严禁删除或覆盖两端 `.gitignore` 忽略范围内的本地已有文件（例如 Mac 本地的 `idea1.md`、`idea1正式版.md`、`doc/`，以及远端的 `experiments/local/`、`runs/`、`external/`），严禁触碰 `/data/fzy/models` 或项目目录外的任何路径。

## 三、目录结构与 Git 提交范围白名单

```text
project/  (Mac: /Users/fzy/Desktop/idea/idea1  |  远端: /data/fzy/project)
├── AGENTS.md                 # [纳入 Git] 项目协作、架构、硬件安全与实验规范
├── README.md                 # [纳入 Git] 项目说明与测试运行入口
├── .gitignore                # [纳入 Git] 忽略规则定义
├── pyproject.toml            # [纳入 Git] Python 包与 pytest 基础配置
├── configs/                  # [纳入 Git] 外部基准锁定 commit 清单、冻结实验协议 JSON 与非敏感配置
│   └── protocols/            # [纳入 Git] 实验启动前预先冻结并计算 SHA-256 的协议配置
├── src/                      # [纳入 Git] 正式结构化核心代码（初期仅保留包骨架，仅合入通过单测验收的通用模块）
│   └── synergy_opt/
├── tests/                    # [纳入 Git] 离线确定性单元测试与回归测试（pytest / unittest）
├── doc/                      # [不提交 Git] 本地研究方案草稿与笔记（同 idea*.md 一并忽略）
├── external/                 # [不提交 Git] 锁定特定 Commit 的外部开源基准源码（如 AlgoTune）
├── experiments/              # [不提交 Git] 本地探索与验证实验目录
│   └── local/
│       └── mvp/              # [不提交 Git] MVP 实验脚本、中间补丁、标定数据与 report.md
└── runs/                     # [不提交 Git] 正式运行产物与原始计时数据（按运行编号独立保存）
```

Git 提交范围硬性规定：
- **仅允许纳入 Git 提交并推送的内容**：根目录 4 个基础工程文件（`AGENTS.md`、`README.md`、`.gitignore`、`pyproject.toml`）以及 **`src/`、`tests/`、`configs/`** 三个核心目录。
- **严禁纳入 Git 提交的内容**：`doc/`、`idea*.md`、`experiments/`（含 `experiments/local/mvp/`）、`external/`、`runs/`、凭据密钥、模型权重、大体积数据及各类缓存临时文件（`.DS_Store`、`__pycache__/`、`.pytest_cache/`、`*.egg-info/`、`.venv/`、`*.log`）。
- 本地实验约束：凡仅用于探索、标定或诊断的材料一律放在 `experiments/local/mvp/`（或各自的 `experiments/local/<实验名>/`），并在该目录的 `report.md` 中记录实验目的、输入、运行命令与实测数据；若实验验证确认某模块需升格为主流程代码，再在独立 `<功能模块>` 分支中补齐 `src/` 实现与 `tests/` 单元测试后正式提交。

## 四、服务器硬件安全与进程隔离测量规范

1. 空闲资源先探后用：
   - 启动本地模型服务（如 `vLLM` 加载 `/data/fzy/models/Qwen3.8-27B` 或 `Qwen3.5-9B`）前，先运行 `nvidia-smi` 检查显卡占用，仅通过 `CUDA_VISIBLE_DEVICES` 绑定空闲 GPU，绝不抢占他人正在使用的显卡。
   - 运行性能评测前，先运行 `lscpu` 与系统负载检查挑选空闲的独立物理 CPU 核，不在高负载核或模型推理线程所在核上测速。
2. 独立子进程与线程隔离计时：
   - 任何基线、单补丁或补丁组合在任意输入规模下的计时与内存测量，必须在**全新启动的独立子进程**中通过 `taskset -c <空闲物理核>` 串行执行。不在同一个长生命周期进程内连续评测多个候选，以消除跨候选缓存污染并避免 `ru_maxrss` 历史峰值内存不回落造成的物理内存误记。
   - 默认评测子进程显式设置 `OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`NUMEXPR_NUM_THREADS=1`；仅在显式评估多核并行补丁时，固定绑定预设数量的空闲物理核并单独记录配置。
   - 硬件缓存计数器（`perf`）作为可选降级信号：权限不可用时记录为 `unavailable`，不改变正确性或计时结论。
3. 超时与测试先行纪律：
   - 所有候选程序执行与外部命令均设置显式超时上限。
   - 沙箱计时、子进程峰值物理内存读取、超时拦截、多随机种子校验、`cProfile` 分段耗时解析、`ast` 函数合并以及六种筛选器与总成本核算公式等确定性代码，必须先用手工构造的离线样例通过 `pytest` 单元测试后，方可接入大模型运行真实实验。

## 五、科研诚信与阶段实验隔离红线

1. 必须使用锁定具体 Git Commit 的官方开源基准（如 `AlgoTune`，锁定哈希记录于 `configs/`）；若网络阻断无法获取官方源码，立即报告阻断证据，严禁编写人工合成玩具题冒充官方基准。
2. 所有候选补丁与组合必须在多组未见随机种子（如 `seed=101, 202, 303`）上 100% 通过官方验证函数（`is_solution`），未通过、超时或崩溃一律记为无效，严禁硬编码输出、近似跳算或篡改计时。
3. 阶段 A（调试标定题）、阶段 B（压力测试集）与阶段 C（未参与规则设计的普通泛化集）三组任务清单严格物理隔离；阶段 A 调试期间不得在阶段 B/C 题目上生成补丁或试跑参数；进入阶段 B 前须将全部协议参数冻结写入 `configs/protocols/` 并记录 SHA-256；总评测成本必须同时计入微刻度探测耗时与最终 `Top-K` 全尺寸复测耗时，所有正负结果如实汇报。
