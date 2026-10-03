# 质量门流水线使用说明

一条命令跑完所有确定性检查：

```bash
bash quality/check.sh                  # Git Bash，每次改动后跑
quality\check.cmd                      # CMD / PowerShell
bash quality/check.sh --mutate         # 关键节点追加变异测试（慢）
```

## 检查项与文章概念的对应关系

| 文章里的角色 | 本流水线的实现 |
|---|---|
| 规格定义器（Gherkin/QA 流程） | pytest 测试即规格（需要业务语言可加 pytest-bdd） |
| 编码器 | ZCode agent 本体 |
| 清理器（复杂度分析+代码审查） | radon 圈复杂度门 + CRAP 门 |
| 强化器（变异测试+100%覆盖） | `--mutate`（内置 AST 变异引擎）+ 覆盖率下限 |
| QA 流程 | pytest 全量回归（阶段 1） |

## 各门禁的含义

- **总覆盖率 >= min_coverage**（默认 85%）：防止大面积无测试代码混进来。
- **单函数圈复杂度 <= max_cc**（默认 8）：复杂度是“函数里有多少条独立路径”，
  超标说明该拆函数了。
- **单函数 CRAP <= max_crap**（默认 8）：公式 `cc² × (1−cov)³ + cc`，
  同时惩罚“复杂”和“复杂却没测试”。100% 覆盖时 CRAP = 复杂度本身；
  0% 覆盖时快速爆炸。这是 Bob 大叔说的那把尺子：人类 4 分，Agent 放宽到 6~8。
- **变异测试（可选，慢）**：把代码故意改坏（`<` 改 `>`、`+` 改 `-`、
  数字 +1、`and`/`or` 互换），每次改动后测试套件必须失败。测试没抓住的
  改动叫“存活变异体”，存在存活变异体 = 测试有漏洞，需要补测试。
  引擎是脚本内置的 AST 实现（mutmut 3.x 不支持原生 Windows，故自研；
  在 WSL/Linux 上跑大项目可换 mutmut 提速）。
  当前实现位于 `quality/mutation.py`：复制项目到临时目录，在副本中先运行
  相同测试基线，并核对目标模块从副本导入。变异仅写入副本；不改原始源码，
  不清理工作树的缓存。使用 `-I -B` 隔离 Python 环境并禁止写入字节码。

  只有运行阶段的断言失败才记为检出。空套件、全部跳过、收集失败、内部错误、
  未加载目标模块、导入越界、超时和缺少运行证据都会使阶段失败，不能拿来提高
  检出率。每个子进程有 300 秒上限；超时表示需要诊断，不能冒充断言检出。
  `scripts/run_mutation_subset.py` 同样通过这一隔离入口执行。完整产品变异可能耗时很长，
  普通质量门通过不等于已经完成全量变异检查。

## 复制到新项目（推荐：一键引导）

用户习惯为新任务新建文件夹。在目标文件夹里运行：

```
python path\to\quality\bootstrap.py
python path\to\quality\bootstrap.py D:\某个新任务   # 指定路径
python path\to\quality\bootstrap.py --src .        # 平铺布局
```

它会：复制 quality/ + AGENTS.md + requirements-dev.txt + .gitignore →
生成 config.toml → 放最小绿基线（src/main.py + tests/test_main.py，仅当无代码时）→
建 .venv 装依赖 → 首跑质量门确认全绿。已有 quality/ 时自动跳过（重装加 --force）。

配合 `~/.zcode/AGENTS.md` 里的用户级规则，任何新文件夹里开的 ZCode 会话
都会自动知道先引导、后干活、门禁不过不汇报。

手动方式（等价）：复制 `quality/`、`AGENTS.md`、`requirements-dev.txt` 三样，
`python -m venv .venv && .venv/Scripts/python -m pip install -r requirements-dev.txt`，
再改 `quality/config.toml` 的 `src_dirs` / `test_dirs`。
5. 首次运行按失败清单逐项修复，直到全绿，之后再开始让 Agent 干活。

## 阈值调优建议

本项目的覆盖率 85%、CC 8、CRAP 8 是固定要求，见 `config.toml`。
不得为当前改动过门禁而放宽；修改实现、增加有意义的测试、拆分复杂函数。
上面的新项目引导说明属于通用模板来源，不要求 AutoXPS 开发者安装 ZCode 或重新引导仓库。
