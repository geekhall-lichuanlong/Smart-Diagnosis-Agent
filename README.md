# Smart-Diagnosis-Agent：多智能体智能辅助诊疗系统

面向医院门诊辅助接诊场景，围绕 **分诊、问诊、检查、诊断与治疗** 全链路任务，构建基于 **动态患者认知模拟**、**交互式有向无环策略图（DAG）优化** 与 **跨阶段统一蒸馏** 的多智能体临床辅助决策框架。

---

## 核心特性

1. **动态患者模拟与检索增强**：拆解历史脱敏病历隔离初诊主诉与受控检查底牌，构建维护动态认知状态的模拟患者智能体与相似病例向量检索库，还原门诊患者随追问逐步补充病情的真实交互过程。
2. **交互式策略图优化（GRPO + LoRA）**：将症状追问（`search`）、相似病例检索工具（`tool`）与临床鉴别推理（`solve`）统一建模为可执行有向无环策略图（DAG）；引入评论审核智能体（`Critic`）结合患者反馈动态增补节点与依赖边修复漏采证据，并基于 `Qwen3-4B` 联合约束图结构有效性与任务准确率。
3. **跨阶段图剪枝与统一模型蒸馏（SFT + LoRA）**：通过单节点反事实删减的奖励变化剪除冗余节点，利用嵌入余弦相似度合并跨阶段重复动作以合成全流程统一策略图；经 SFT 微调统一规划器与各阶段专用决策模型，实现单次跑图、共享证据轨迹并发输出全套诊疗建议。

---

## 系统架构

```mermaid
flowchart TD
    subgraph Stage1["阶段一：单阶段交互式策略图强化学习优化"]
        P0["初诊主诉与患者动态认知状态"] --> Planner["单阶段策略规划器 (Qwen3-4B)"]
        Planner --> DAG["可执行 DAG 策略图 (追问 / 检索 / 推理)"]
        DAG --> Exec["拓扑执行器 & 相似病例检索"]
        Exec <--> Patient["动态模拟患者智能体"]
        Exec --> Critic["Critic 审核智能体 (结合反馈动态增改节点)"]
        Critic --> FrozenDec["冻结决策模型评估"]
        FrozenDec --> GRPO["GRPO + LoRA 参数更新 (结构奖励 + 任务奖励)"]
        GRPO -.-> Planner
    end

    subgraph Stage2["阶段二：跨阶段策略图剪枝整合与统一蒸馏"]
        DAGs["五阶段高分策略图集合"] --> Prune["单节点删减奖励差评估 (剪除冗余节点)"]
        Prune --> Merge["嵌入余弦相似度去重 & 跨阶段依赖重建"]
        Merge --> UniDAG["全流程统一策略图语料"]
        UniDAG --> UniPlanner["SFT 微调：统一策略规划器"]
        UniDAG --> TaskHeads["SFT 微调：分诊 / 问诊 / 检查 / 诊断 / 治疗专用决策头"]
    end

    Stage1 --> Stage2
```

---

## 目录结构

| 目录 / 文件 | 功能说明 |
| :--- | :--- |
| `inference_code/` | 分诊（一级/二级）、问诊与选检、检查报告解读、临床诊断及治疗方案生成的推理脚本 |
| `train_code/` | 基于 `TRL (GRPOTrainer)` 与 `PEFT (LoRA)` 的策略规划器与 Critic 审核模型训练脚本 |
| `reward_fun/` | 图结构合法性约束、工具调用校验及各临床阶段任务对齐奖励函数 |
| `tools/` | DAG 策略图拓扑执行器、动态患者交互模块、相似病例检索、依赖解析与 LoRA 权重合并工具 |
| `prompt/` | 策略图规划、DAG 结构化转换、节点执行、Critic 反馈修复及模拟患者交互中文提示词模板 |
| `util/` | 统一模型服务客户端（OpenAI 兼容接口）、Embedding 向量计算与病例库构建工具 |

---

## 快速开始

### 1. 环境变量配置

推理与工具调用通过 `OpenAI` 兼容接口统一调度，运行前配置模型与向量服务环境变量：

```bash
# 主规划与推理模型接口配置
export LLM_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
export LLM_API_KEY="your_api_key"
export LLM_MODEL="qwen3-4b"

# Critic 审核模型接口配置
export CRITIC_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
export CRITIC_API_KEY="your_api_key"
export CRITIC_MODEL="qwen3-4b"
```

### 2. 第一阶段：策略图强化学习微调（GRPO + LoRA）

指定基座模型（如 `Qwen3-4B`）与输出路径启动单阶段规划器或 Critic 训练：

```bash
export SDA_TRAIN_MODEL="/path/to/Qwen3-4B"
export SDA_OUTPUT_DIR="./outputs/task1_policy_lora"

python train_code/task1_1_policy_train.py
python train_code/task1_1_critic_train.py
```

### 3. 权重合并与全链路策略图推理

将训练得到的 LoRA 适配器合并至基座模型后，通过 `tools/execute_DAG.py` 与 `inference_code/` 执行拓扑图取证与多阶段诊疗建议生成：

```bash
python tools/lora_merge.py \
  --base-model /path/to/Qwen3-4B \
  --adapter ./outputs/task1_policy_lora \
  --output-dir ./outputs/merged_planner
```
