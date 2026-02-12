## 多 Skill RAG+LLM Demo

这是一个简单的 **RAG（检索增强生成）+ 大模型 Skill** 示例，包含多个 Skill，并支持由大模型自动选择 Skill：

- `sales_qa`：销售/产品问答（RAG）
- `sales_script`：销售话术生成（纯 LLM）
- `medical_qa`：医疗科普问答（RAG，非医疗建议）

你可以把它理解为：**多个 Skill + 一个由大模型驱动的路由器**。

---

### 1. 环境准备

```bash
cd mel_skill_first_pro
python3 -m venv .venv
source .venv/bin/activate  # Windows 用 .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 配置 Gemini 接口（`LLM_wrapper.py`）

本项目当前版本不再依赖 OpenAI Key。  
请在 `rag_demo/LLM_wrapper.py` 中确认以下配置可用：

- `API_TOKEN`
- `BASE_URL`
- `model_name`（默认 `gemini-2.5-pro`）

> 注意：请在项目根目录执行 `python -m ...` 命令，不要在 `rag_demo/` 子目录里执行。

### 3. 构建本地知识向量库（销售 + 医疗）

```bash
python -m rag_demo.ingest
python -m rag_demo.ingest_medical
```

执行成功后，会在 `rag_demo/` 下生成：

- `vector_store.npz`：销售知识向量库
- `vector_store_medical.npz`：医疗科普向量库

### 4. 运行多 Skill 路由 Demo

```bash
python -m rag_demo.router
```

然后在命令行中输入各种问题，例如：

- “这款智能血压计的适用人群有哪些？”（偏销售问答）
- “客户说他已经有一台血压计了，我该怎么说？”（偏销售话术）
- “为什么要在家里自己监测血压？”（偏医疗科普）

输入 `exit` 或 `quit` 退出。

> 路由器会先根据 `skills/*.json` 的描述自动选 Skill。  
> 如果模型返回格式不规范，程序会进行解析兜底并回退到规则路由。

### 5. 项目结构

```text
mel_skill_first_pro/
  ├── data/
  │   ├── sales_knowledge.md        # 销售/产品领域知识
  │   └── medical_knowledge.md      # 医疗/健康监测科普知识（非医疗建议）
  ├── skills/
  │   ├── sales_qa.json             # Skill 描述：销售问答
  │   ├── sales_script.json         # Skill 描述：销售话术
  │   └── medical_qa.json           # Skill 描述：医疗科普
  ├── rag_demo/
  │   ├── __init__.py
  │   ├── ingest.py                 # 构建销售向量库
  │   ├── ingest_medical.py         # 构建医疗向量库
  │   ├── LLM_wrapper.py            # Gemini 调用封装
  │   └── router.py                 # 多 Skill：大模型路由 + 调用各 Skill
  ├── requirements.txt
  └── README.md
```

你可以在此基础上：
- 为不同业务域添加新的 `xxx_knowledge.md` + `ingest_xxx.py` + 对应 Skill 函数
- 将 `router.py` 中的 Skill 函数改造成 HTTP 接口或工具函数，挂到你的 Agent 框架中
- 根据自己的平台规范，把每个 Skill 的说明迁移到 `SKILL.md` / `xxx_skill.md` 等描述文件

