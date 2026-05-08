# LangGraph Agentic Flow 学习示例

本仓库的**目的在于学习**如何使用 [**LangGraph**](https://github.com/langchain-ai/langgraph) 搭建 **Agentic Flow**（智能体工作流）：用**共享状态（State）**在多个节点间传递上下文，并用**条件边**实现「反思—重写—再评判」的循环，而不是仅用一条线性 Chain。

运行时通过 **DeepSeek** 的 OpenAI 兼容接口调用大模型（如 `deepseek-v4-pro`），LangGraph 只负责编排；模型接入集中在 `llm.py`，便于替换其他兼容服务。

---

## Agent 在做什么（流程概览）

1. **Planner**：根据用户问题生成简明研究计划。  
2. **Research**：按计划写出详细草稿（`draft`）。  
3. **Critic**：对草稿打分，按要求输出 **`VERDICT: PASS`** 或 **`VERDICT: FAIL`**，并说明问题。  
4. **条件路由**：  
   - 判 **PASS**，或重写次数已达上限 → 进入 **Final**，输出 `final_answer`；  
   - 否则 → **Rewrite** 根据批评修改草稿，**`retry_count` 加 1**，再回到 **Critic**。  

```text
START → planner → research → critic →┬→ final → END
                                      └→ rewrite → critic （循环，有次数上限）
```

---

## 代码框架（目录与职责）

仓库根目录（核心代码在 `src/research_agent/`）：

```text
LangGraph_AgenticAI/
├── README.md                 # 本说明
├── requirements.txt          # Python 依赖
├── .gitignore                # 忽略 .env / 虚拟环境等
└── src/
    └── research_agent/
        ├── __init__.py       # 包入口，导出 build_app
        ├── state.py          # AgentState（TypedDict：query、plan、draft、critique 等）
        ├── config.py        # 从环境变量 /.env 读取配置
        ├── llm.py            # DeepSeek OpenAI 兼容封装（推理与 thinking 参数）
        ├── nodes.py          # 各节点：planner / research / critic / rewrite / final
        ├── routing.py        # verdict 解析 + critic 之后的条件路由
        ├── graph.py          # StateGraph：注册节点、边、条件边、compile()
        └── main.py           # CLI：invoke 整张图并打印结果
```

**LangGraph 相关要点（对照代码阅读）**

| 概念 | 在本项目中的位置 |
|------|------------------|
| State | `state.py` 的 `AgentState` |
| Node | `nodes.py`，经 `partial` 注入 `chat` / `settings` |
| 普通边 | `graph.py` 中 `add_edge`（含 `START` / `END`） |
| 条件边 | `graph.py` 中 `add_conditional_edges`，路由函数见 `routing.py` |
| 编译与运行 | `graph.py` 的 `build_app()` → `compile()`；`main.py` 的 `invoke()` |

---

## 环境要求

- **Python 3.10+**（推荐 3.11 / 3.12；部分环境下 3.14 可能收到上游库的兼容性提示）  
- 有效的 **DeepSeek API Key**（[DeepSeek 开放平台](https://platform.deepseek.com/)）

---

## 运行步骤

### 1. 克隆或进入项目目录

```bash
cd LangGraph_AgenticAI
```

### 2. （推荐）创建虚拟环境并安装依赖

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. 配置环境变量

在项目根目录新建 **`.env`**（**不要**提交到 Git；本仓库已在 `.gitignore` 中忽略 `.env`），至少包含：

```env
DEEPSEEK_API_KEY=你的密钥
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-pro
```

可选：

```env
MAX_REWRITE_ROUNDS=3          # Critic 不通过时最多重写轮数；0 表示不重写直接收尾
DEEPSEEK_REASONING_EFFORT=high
DEEPSEEK_THINKING_ENABLED=true
DEEPSEEK_TEMPERATURE=0.7
DEEPSEEK_TIMEOUT_SECONDS=120
```

应用启动时会通过 `python-dotenv` 自动加载当前工作目录下的 `.env`。

### 4. 设置 `PYTHONPATH` 并运行

项目以 `src` 为包根，需把 `src` 加入模块搜索路径。

**PowerShell（仓库根目录）：**

```powershell
$env:PYTHONPATH = "src"
python -m research_agent.main "请你用条目式简述 RAG 的基本流程与应用场景。"
```

**CMD：**

```cmd
set PYTHONPATH=src && python -m research_agent.main "你的问题"
```

不传参数时使用 `main.py` 内置的中文示例问题（仍会调用真实 API）。

---

## 学习时可关注的文件顺序

建议按：**`state.py` → `llm.py` → `nodes.py` → `routing.py` → `graph.py` → `main.py`** 顺序阅读，对应「数据结构 → 模型调用 → 业务步骤 → 分支逻辑 → 图装配 → 入口」。

---

## 免责声明

本项目仅作 **LangGraph 与 Agentic Flow 学习与实验**之用；生成内容不构成专业建议，调用云端 API 可能产生费用，请遵守 DeepSeek 与 GitHub 等服务条款。
