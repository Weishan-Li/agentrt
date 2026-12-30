# agentrt

在 LangGraph 之上自研的可复用 Agent Runtime（harness 层）。编排交给 LangGraph，工具、上下文、记忆、权限、校验、运行时控制、可观测七个模块自研，每个模块可单独开关，用消融实验量化各自的贡献。

当前进度：**M2 上下文 + 校验进行中**，M0、M1 已完成。[5 题迷你评测集](evals/swebench/README.md)最近两轮解决 4/5 和 3/5。

## 目前包含什么

| 部分 | 位置 | 说明 |
| --- | --- | --- |
| 主图 | `agentrt/runtime/graph.py` | 上下文组装 → 模型调用 → 工具执行 → 终止判断，步数上限；模型停止调用工具时先检查结果，不通过就退回继续修 |
| 模型适配 | `agentrt/models.py` | 任意 OpenAI 兼容接口，温度默认 0；`AGENTRT_THINKING` 开关思考模式，并在后续请求中回传思考内容（DeepSeek 用工具时的要求） |
| 上下文组装 | `agentrt/context/assembler.py` | 固定顺序：系统区 → 任务区 → 工作区 |
| 上下文预算 | `agentrt/context/manager.py` | 每次请求都不超过 Token 预算（默认 128,000，含回复预留）：先去掉已过时的工具输出，再把较早的大段输出移到文件，只留预览和路径；仍放不下时以 `context_limit` 结束。成批处理，减少前缀缓存失效；`--context-tokens 0` 关闭 |
| 对话总结 | `agentrt/context/summary.py` | 上面的筛选还不够时，让模型把较早的轮次总结成已完成事项、关键发现、未决问题三段，原文存到 `.agentrt/history/`。格式不对就带着原因重试，最多两次；仍失败则只用筛选。费用计入本次运行；`--no-summary` 关闭 |
| 探索子 Agent | `agentrt/runtime/explore.py` | `--explore` 开启。大范围搜索交给子 Agent 在独立上下文里做，主 Agent 只收到带 `路径:行号` 的结论。子 Agent 只能用只读工具，有自己的步数上限；到上限时返回说明原因的失败。用量和工具调用计入本次运行 |
| 结构化输出 | `agentrt/validation/structured.py` | 要求模型按 Pydantic 定义回复 JSON，不合格时说明原因再问，供总结等步骤使用 |
| 工具注册中心 | `agentrt/tools/registry.py` | 声明参数 Schema、风险等级、幂等性、超时、重试、降级和可见角色；声明有误在启动时报错 |
| 工具执行器 | `agentrt/tools/executor.py` | 参数校验、只读调用并行、超时、只对幂等工具重试、降级；超过 20 KB 的输出存到 `.agentrt/`，只回摘要和路径 |
| 内置工具 | `agentrt/tools/basic.py` | `read_file`、`list_dir`、`grep`、`edit_file`、`run_command`；文件工具的路径限定在仓库内，`.git` 只读；`run_command` 交给沙箱执行 |
| MCP 接入 | `agentrt/tools/mcp_tools.py` | 外部 MCP Server 的工具注册进同一个注册中心，校验、超时、重试、追踪一视同仁 |
| 调用追踪 | `agentrt/observability/tool_trace.py` | 每次工具调用记录参数摘要、耗时、状态、重试次数、是否降级、调用者；`--trace FILE` 导出 JSONL |
| 用量与费用 | `agentrt/observability/usage.py` | 每次模型调用记录输入（含缓存命中）、输出（含思考）Token 和费用，按调用时刻区分 DeepSeek 高峰/空闲价；其他模型用 `AGENTRT_PRICE_*` 环境变量配置价格 |
| 沙箱 | `agentrt/sandbox/` | 每次运行一个 Docker 容器，模型的命令只在里面执行：默认断网，限制内存、CPU 和进程数，非 root 且无特权，超时会杀掉容器里的所有相关进程 |
| 结果校验 | `agentrt/validation/` | 模型说完成不算数，由程序跑测试、检查改动；见[结果校验](#结果校验) |
| 命令行 | `agentrt/cli.py` | `agentrt run --repo ... --task ...`，每轮和结束时打印用量与费用 |
| 示范 Agent | `examples/coding_agent/` | 编程 Agent 的系统提示词 |
| 演示仓库 | `examples/buggy_repo/` | 一个带 bug 的小仓库 |


## 快速开始

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest -q
```

真实运行需要启动 Docker，并先配模型：把 `.env.example` 复制成 `.env`，填入接口地址、密钥和模型名。然后在演示仓库的副本上跑（Agent 会改文件，不要直接对 `examples/buggy_repo` 跑）：

```powershell
Copy-Item -Recurse examples\buggy_repo $env:TEMP\buggy_repo
.venv\Scripts\agentrt run --repo $env:TEMP\buggy_repo --task "test_calc.py 里的测试失败了，修好 calc.py" --setup "pip install -q pytest" --test "python -m pytest -q" --require-all-pass
```

## 沙箱

模型执行的命令只在容器里跑，仓库目录挂载在 `/workspace`。容器默认没有网络，依赖通过 `--setup` 提前安装：这条命令由你指定，在 Agent 启动前执行，期间只能经代理访问白名单里的主机，执行完网络就被移除。

| 参数 | 说明 |
| --- | --- |
| `--image` | 使用的镜像，默认 `python:3.12-slim`。需要系统软件包时请自己做镜像 |
| `--setup` | 安装依赖的命令，例如 `"pip install -q -r requirements.txt"` |
| `--allow-host` | 安装阶段允许访问的 HTTPS 主机，可重复；默认 `pypi.org` 和 `files.pythonhosted.org` |
| `--no-sandbox` | 不用容器，直接在本机执行命令，只用于可信场景 |

沙箱管的是 `run_command`。文件工具在本机进程里执行，靠路径检查限定在仓库内；MCP Server 也在沙箱之外运行，只接入你信任的。Agent 改过的代码在你自己的机器上运行之前，请先看一遍 diff。

## 结果校验

加上 `--test` 后，程序在 Agent 开始前先跑一遍测试作为基线，Agent 说完成时再跑一遍。以下情况不通过，具体问题会发回给 Agent 继续修：

- 原来通过的测试现在失败、被跳过或消失，或者新增的测试失败
- 原有测试被删除或改弱。Python 文件按语法树比较，只允许新增测试、断言和参数化用例；其他测试文件只允许加行
- 改了允许范围以外的文件（设置了 `--allow-path` 时）

最多退回 3 次，每次算一步。仍不通过或步数用完时以 `check_failed` 结束，工作目录保持原样。

| 参数 | 说明 |
| --- | --- |
| `--test` | 测试命令，在沙箱里执行。命令里用到 pytest 时能逐条对比；其他测试工具只看退出码，因此要求开始前是通过的 |
| `--require-all-pass` | 开始前就失败的测试也必须通过，用于任务就是修好它们的情况。默认只列出，不算 Agent 的错 |
| `--allow-path` | 只允许改动匹配的文件，例如 `"src/**"`，可重复 |
| `--allow-test-changes` | 允许修改和删除原有测试，用于任务本身要改变预期行为的情况 |
| `--test-timeout` | 跑一遍测试的超时秒数，默认 900 |

已知的限制：时好时坏的测试可能被误算成 Agent 改坏的；测试和 Agent 在同一个容器里执行，能拦住偷懒，拦不住存心伪造测试环境的行为。

## 接入 MCP Server

`--mcp-config` 指定一个 JSON 文件，格式和其他 MCP 客户端的 `mcpServers` 相同，本地（`command`）和远程（`url`）都支持：

```json
{
  "mcpServers": {
    "git": {
      "command": "python",
      "args": ["-P", "-m", "mcp_server_git", "--repository", "${WORKSPACE}"],
      "cwd": "${WORKSPACE}",
      "tools": ["git_log", "git_show", "git_diff_unstaged"],
      "trustAnnotations": true
    }
  }
}
```

这个例子在 `examples/coding_agent/mcp.json`，需要先激活虚拟环境。工具名会加上 Server 名作前缀，例如 `git_git_log`。除通用字段外还支持：

| 字段 | 说明 |
| --- | --- |
| `tools` | 只注册列出的工具，不写则全部注册 |
| `trustAnnotations` | 是否采信 Server 自己标注的只读、幂等等信息。默认 `false`：所有工具按危险工具处理，不并行、不重试 |
| `timeout` | 单次调用的超时秒数，默认 60 |
| `roles` | 只对这些 Agent 角色可见 |

`args`、`env`、`cwd`、`headers` 里可以写 `${变量名}` 引用环境变量，`${WORKSPACE}` 是 `--repo` 的绝对路径。令牌请用环境变量引用，不要直接写进文件。`cwd` 设成仓库目录时，用 Python 启动的 Server 要加 `-P`，否则仓库里的同名文件会被当成模块执行。

## 评测

[`evals/swebench/`](evals/swebench/README.md) 用 5 道 SWE-bench Lite 题目和官方判分工具检查每个版本。2026-12-28 用 `deepseek-flash`（开启思考）跑了两轮，分别解决 4/5 和 3/5，费用 0.31 和 0.24 元。样本很小，只用于版本之间的对比。

模型选择和完整消融实验的预算见[决定记录](docs/decisions/0001-models-and-ablation-budget.md)。

## 里程碑

- [x] M0 骨架
- [x] M1 工具层 + 沙箱 + MCP
- [ ] M2 上下文 + 校验（Token 预算、结果校验、对话总结、探索子 Agent 已完成，效果待测）
- [ ] M3 运行时控制
- [ ] M4 权限
- [ ] M5 记忆 + 服务化
- [ ] M6 评测与发布

## License

[MIT](LICENSE)
