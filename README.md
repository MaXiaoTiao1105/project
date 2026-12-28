# Synergy-Opt (`project`)

面向复杂 Python 程序性能优化的交互感知搜索、多规模保守筛选与补丁合成项目。

## 目录结构

- `AGENTS.md`：项目协作、目录边界、硬件隔离与分阶段实验规范。
- `configs/`：外部开源基准锁定版本清单及预先冻结的实验协议配置（`configs/protocols/`）。
- `src/synergy_opt/`：经过离线单元测试验收的结构化核心代码。
- `tests/`：离线确定性单元测试与回归测试。
- `experiments/local/mvp/`（Git 忽略）：本地探索、阶段 A 调试标定与最小验证实验目录。
- `external/`、`runs/`、`doc/`（Git 忽略）：外部基准源码、运行产物与本地研究文档。

## 运行离线测试

```bash
pytest
# 或在未安装 pytest 的最小环境中运行：
PYTHONPATH=src python3 -m unittest discover -s tests
```
