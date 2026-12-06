"""Task-specific inference experiment notes and code fragments."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import os
from util.utils import *
import ast


# Set the 1-based shard index when running the experiment blocks below.
# process = 1

# ## 生成策略
# with open('artifacts/ablations/policy_sft/task4/policy_prompt_test.json', 'r', encoding='utf-8') as file:
#     train_prompt = json.load(file)

# policy_all = {}

# # for key, value in tqdm(train_prompt.items()):

# split_data = split_list_into_parts(list(train_prompt.items()), 20)
# for key, value in tqdm(split_data[process-1], desc="Case"):
#     response = get_llama_api(max_token=10000, temperature=0, system_role='', user_input=value).split('</think>')[-1]
#     policy_all[key] = response

# with open(F'artifacts/ablations/grpo_policy_exp/policy_test_task4_{process}.json', 'w', encoding='utf-8') as file:
#     json.dump(policy_all, file, indent=4, ensure_ascii=False)

# ## 合并
# policy_train_data_all = {}
# for num in range(1, 21):
#     with open(f'artifacts/experiments/node_type_ablation/result/task4/result_inference_prompt_wo_tool_{num}.json', 'r', encoding='utf-8') as file:
#         policy_train_data_part = json.load(file)
#     for key, value in policy_train_data_part.items():
#         policy_train_data_all[key] = value

# with open(F'artifacts/experiments/node_type_ablation/result/task4/result_inference_prompt_wo_tool.json', 'w', encoding='utf-8') as file:
#     json.dump(policy_train_data_all, file, indent=4, ensure_ascii=False)

# print(len(policy_train_data_all))

# ## 执行策略
# from tools.execute_DAG_task4 import *

# with open(F'artifacts/unified_model/policy_rebuild_test.json', 'r', encoding='utf-8') as file:
#     policy_train_data = json.load(file)

# with open(f'inference_process_data/task4/policy/pre_data_test_data.json', 'r', encoding='utf-8') as file:
#     pre_data = json.load(file)

# inference_prompt = {}

# split_data = split_list_into_parts(list(policy_train_data.items()), 20)
# for key, value in tqdm(split_data[process-1], desc="Case"):
# # for key, value in policy_train_data.items():

#     try:
#         # plan_DAG = ast.literal_eval(value)
#         plan_DAG = value
#         sft_input = execute_DAG_task4(key, plan_DAG, pre_data[key], train_executor=True, inference_con=False, node_weight=False)
#         # print(sft_input)
#         inference_prompt[key] = sft_input
#     except:
#         continue

# with open(F'artifacts/experiments/multi_turn/turn3/task4/inference_prompt_{process}.json', 'w', encoding='utf-8') as file:
#     json.dump(inference_prompt, file, indent=4, ensure_ascii=False)

# ##  合并
# for file_name in ['interaction', 'think', 'tool']:
#     inference_test_all = {}
#     for num  in range(1, 21):
#         with open(f'artifacts/experiments/node_type_ablation/result/task4/result_wo_{file_name}_{num}.json', 'r', encoding='utf-8') as file:
#             inference_test_part = json.load(file)
#         for key, value in inference_test_part.items():
#             inference_test_all[key] = value

#     with open(F'artifacts/experiments/node_type_ablation/result/task4/result_wo_{file_name}.json', 'w', encoding='utf-8') as file:
#         json.dump(inference_test_all, file, indent=4, ensure_ascii=False)

#     print(len(inference_test_all))

# # 直接推理 
# for file_name in ['interaction', 'think', 'tool']:

#     with open(f'artifacts/experiments/node_type_ablation/task4/inference_prompt_wo_{file_name}.json', 'r',  encoding='utf-8') as file:
#         inference_test = json.load(file)

#     result = {}

#     split_data = split_list_into_parts(list(inference_test.items()), 20)
#     for key, value in tqdm(split_data[process-1], desc="Case"):
#     # for key, value in tqdm(inference_test.items()):
#         response = get_llama_api(max_token=10000, temperature=0, system_role='', user_input=value).split('</think>')[-1]
#         # response = gpt_55(max_token=10000, temperature=0, system_role='', user_input=value)
#         result[key] = response

#     # with open(F'artifacts/ablations/sft_policy_data/result_task4.json', 'w', encoding='utf-8') as file:
#     #     json.dump(result, file, indent=4, ensure_ascii=False)

#     with open(F'artifacts/experiments/node_type_ablation/result/task4/result_wo_{file_name}_{process}.json', 'w', encoding='utf-8') as file:
#         json.dump(result, file, indent=4, ensure_ascii=False)

# # 直接推理 (断点)
# import json
# import os
# from pathlib import Path
# from tqdm import tqdm


# # 读取推理数据
# inference_path = Path(
#     "artifacts/experiments/SmartDiagAgent_wo_DPA/evopatient/task4/inference_prompt.json"
# )

# with inference_path.open("r", encoding="utf-8") as file:
#     inference_test = json.load(file)


# # 每个 process 使用独立的结果文件
# output_path = Path(
#     f"artifacts/experiments/SmartDiagAgent_wo_DPA/evopatient/task4/"
#     f"result_gpt55_{process}.json"
# )
# output_path.parent.mkdir(parents=True, exist_ok=True)


# # 读取已经生成的结果
# if output_path.exists():
#     with output_path.open("r", encoding="utf-8") as file:
#         result = json.load(file)

#     if not isinstance(result, dict):
#         raise ValueError(f"结果文件格式错误，应为字典：{output_path}")

#     print(f"已读取 {len(result)} 条历史结果，将继续生成未完成病例。")
# else:
#     result = {}


# # 将数据划分成20份，选择当前进程负责的部分
# split_data = split_list_into_parts(
#     list(inference_test.items()),
#     20,
# )
# current_process_data = split_data[process - 1]


# # 找出当前进程尚未完成的病例
# pending_data = [
#     (key, value)
#     for key, value in current_process_data
#     if key not in result
# ]

# print(
#     f"Process {process}: "
#     f"总计 {len(current_process_data)} 条，"
#     f"已完成 {len(current_process_data) - len(pending_data)} 条，"
#     f"剩余 {len(pending_data)} 条。"
# )


# for key, value in tqdm(pending_data, desc=f"Process {process}"):

#     response = gpt_55(
#         max_token=10000,
#         temperature=0,
#         system_role="",
#         user_input=value,
#     )

#     result[key] = response

#     # 先写入临时文件，再原子替换正式结果文件。
#     # 避免保存过程中程序中断导致正式 JSON 文件损坏。
#     temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")

#     with temporary_path.open("w", encoding="utf-8") as file:
#         json.dump(
#             result,
#             file,
#             indent=4,
#             ensure_ascii=False,
#         )

#     os.replace(temporary_path, output_path)


# print(
#     f"Process {process} 推理完成，"
#     f"共保存 {len(result)} 条结果至：{output_path}"
# )
