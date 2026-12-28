# agentrt

在 LangGraph 之上自研的可复用 Agent Runtime（harness 层）。编排交给 LangGraph，工具、上下文、记忆、权限、校验、运行时控制、可观测七个模块自研，每个模块可单独开关，用消融实验量化各自的贡献。

当前进度：**M0 代码完成，待真实模型验收；M1 进行中**（工具层已完成，剩 Docker 沙箱和 MCP 接入）。

## 目前包含什么

| 部分 | 位置 | 说明 |
| --- | --- | --- |
| 主图 | `agentrt/runtime/graph.py` | 上下文组装 → 模型调用 → 工具执行 → 终止判断，步数上限 |
| 模型适配 | `agentrt/models.py` | 任意 OpenAI 兼容接口，温度默认 0 |
| 上下文组装 | `agentrt/context/assembler.py` | 固定顺序：系统区 → 任务区 → 工作区 |
| 工具注册中心 | `agentrt/tools/registry.py` | 声明参数 Schema、风险等级、幂等性、超时、重试、降级和可见角色；声明有误在启动时报错 |
| 工具执行器 | `agentrt/tools/executor.py` | 参数校验、只读调用并行、超时、只对幂等工具重试、降级；超过 20 KB 的输出存到 `.agentrt/`，只回摘要和路径 |
| 内置工具 | `agentrt/tools/basic.py` | `read_file`、`list_dir`、`grep`、`edit_file`、`run_command`；路径限定在仓库内，命令超时会杀掉整个进程树，子进程拿不到 API 密钥 |
| 调用追踪 | `agentrt/observability/tool_trace.py` | 每次工具调用记录参数摘要、耗时、状态、重试次数、是否降级、调用者；`--trace FILE` 导出 JSONL |
| 用量与费用 | `agentrt/observability/usage.py` | 每次模型调用记录输入（含缓存命中）、输出（含思考）Token 和费用，按调用时刻区分 DeepSeek 高峰/空闲价；其他模型用 `AGENTRT_PRICE_*` 环境变量配置价格 |
| 命令行 | `agentrt/cli.py` | `agentrt run --repo ... --task ...`，每轮和结束时打印用量与费用 |
| 示范 Agent | `examples/coding_agent/` | 编程 Agent 的系统提示词 |
| 演示仓库 | `examples/buggy_repo/` | 一个带 bug 的小仓库 |

`run_command` 目前仍直接在本机执行，路径限制管不到命令本身，只在可信的仓库上运行；接下来会移进 Docker 沙箱。

## 快速开始

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest -q
```

真实运行要先配模型：把 `.env.example` 复制成 `.env`，填入接口地址、密钥和模型名。然后在演示仓库的副本上跑（Agent 会改文件，不要直接对 `examples/buggy_repo` 跑）：

```powershell
Copy-Item -Recurse examples\buggy_repo $env:TEMP\buggy_repo
.venv\Scripts\agentrt run --repo $env:TEMP\buggy_repo --task "test_calc.py 里的测试失败了，修好 calc.py"
```

## 里程碑

- [ ] M0 骨架（代码完成，待真实模型验收）
- [ ] M1 工具层 + 沙箱 + MCP
- [ ] M2 上下文 + 校验
- [ ] M3 运行时控制
- [ ] M4 权限
- [ ] M5 记忆 + 服务化
- [ ] M6 评测与发布

## License

[MIT](LICENSE)
