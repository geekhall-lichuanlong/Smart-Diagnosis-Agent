import json
from tqdm import tqdm
import sys
import re
from collections import Counter
import copy
import random
from PIL import Image
import os
import csv
import numpy as np
from collections import OrderedDict
import mimetypes
import base64
from util.config import chat_completion, require_env
from util.embedding import llm_embedding


def gemma_api(user_input):
    return chat_completion("GEMMA", [{"role": "user", "content": user_input}])


def extract_answer(message):
    pattern = r"### Provided Answer\n(.+?)(?=\n### |$)"
    match = re.search(pattern, message, re.DOTALL)
    if match:
        provided_answer = match.group(1).strip()
        # print(provided_answer)
    else:
        print("None")
        sys.exit(0)

    return provided_answer


def extract_question(message):
    pattern = r"### Problem\n(.+?)(?=\n### )"
    match = re.search(pattern, message, re.DOTALL)
    if match:
        provided_question = match.group(1).strip()
        # print(provided_answer)
    else:
        print("None")
        sys.exit(0)

    return provided_question


def extract_option(message):
    pattern = r"### Options\n(.+?)(?=\n### )"
    match = re.search(pattern, message, re.DOTALL)
    if match:
        provided_option = match.group(1).strip()
        # print(provided_answer)
    else:
        print("None")
        sys.exit(0)

    return provided_option


def _text_chat(prefix, max_token, temperature, system_role, user_input, **kwargs):
    return chat_completion(
        prefix,
        [
            {"role": "system", "content": system_role},
            {"role": "user", "content": user_input},
        ],
        max_tokens=max_token,
        temperature=temperature,
        **kwargs,
    )


def get_llama_api(max_token, temperature, system_role, user_input):
    options = os.getenv("LLM_EXTRA_BODY")
    if options:
        options = json.loads(options)
        if not isinstance(options, dict):
            raise ValueError("LLM_EXTRA_BODY must be a JSON object.")
        return _text_chat(
            "LLM", max_token, temperature, system_role, user_input, extra_body=options
        )
    return _text_chat("LLM", max_token, temperature, system_role, user_input)


def get_critic_api(max_token, temperature, system_role, user_input):
    return _text_chat("CRITIC", max_token, temperature, system_role, user_input)


def get_option_str(data):
    result=""
    for key, value in data.items():
        result += f"{key}. {value}\n"
    return result


def split_list_into_parts(input_list, num_parts):
    # 计算每段的大小
    part_size = len(input_list) // num_parts
    remainder = len(input_list) % num_parts  # 计算剩余元素
    
    result = []
    start = 0
    
    for i in range(num_parts):
        # 如果还有剩余元素，当前段增加一个元素
        end = start + part_size + (1 if i < remainder else 0)
        result.append(input_list[start:end])
        start = end
    
    return result


def filter_critic(input_data):

    with open('prompt/extract_critic.txt', 'r', encoding='utf-8') as file:
        extract_answer_prompt_ori = file.read()

    single_critic = input_data
    try:
        result_sentence = single_critic.split(".")[-2]
    except:
        extract_answer_prompt = extract_answer_prompt_ori.replace("{critic}", single_critic)
        final_anwer = get_llama_api(max_token=50, temperature=0, system_role='', user_input=extract_answer_prompt)
        if "false" in final_anwer.lower():
            filter_data = False
        elif "true" in final_anwer.lower():
            filter_data = True
        else:
            print(final_anwer)

        # format_data += 1

        return filter_data

    if "the answer is correct" in result_sentence:
        filter_data = True
    elif "answer is correct" in result_sentence:
        filter_data = True
    elif "the provided answer is correct" in result_sentence:
        filter_data = True
    elif "the answer is wrong" in result_sentence:
        filter_data = False
    elif "the answer is incorrect" in result_sentence:
        filter_data = False
    elif "the provided answer is wrong" in result_sentence:
        filter_data = False
    elif "the provided answer is incorrect" in result_sentence:
        filter_data = False
    elif "partially" in result_sentence:
        filter_data = False
    elif "error" in result_sentence:
        filter_data = False
    elif "not correct" in result_sentence:
        filter_data = False
    else:
        extract_answer_prompt = extract_answer_prompt_ori.replace("{critic}", single_critic)
        final_anwer = get_llama_api(max_token=50, temperature=0, system_role='', user_input=extract_answer_prompt)
        if "false" in final_anwer.lower():
            filter_data = False
        elif "true" in final_anwer.lower():
            filter_data = True
        else:
            print(final_anwer)

    return filter_data


def deduplicate_with_indices(lst):
    seen = {}
    result = []
    for index, value in enumerate(lst):
        if value not in seen:
            seen[value] = index
            result.append((value, index))
    return result


def filter_answer(input_data):

    with open('prompt/extract_answer.txt', 'r', encoding='utf-8') as file:
        extract_answer_prompt_ori = file.read()

    single_pre = input_data
    result_sentence = single_pre.split(".")[0]
    final_anwer = result_sentence[-1]
    if final_anwer not in ['A', 'B', 'C', 'D', 'E']:
        result_sentence = single_pre.split("\n")[0]
        final_anwer = result_sentence[-1]
        if final_anwer not in ['A', 'B', 'C', 'D', 'E']:
            match = re.search(r"\*\*Final Choice\*\*:\s*([A-E])", single_pre)
            if match:
                final_anwer = match.group(1)
            else:
                final_anwer = "None"
            if final_anwer not in ['A', 'B', 'C', 'D', 'E']:
                extract_answer_prompt = extract_answer_prompt_ori.replace("{answer}", single_pre)
                final_anwer = get_llama_api(max_token=50, temperature=0, system_role='', user_input=extract_answer_prompt)
                if "A" in final_anwer:
                    final_anwer = "A"
                elif "B" in final_anwer:
                    final_anwer = "B"
                elif "C" in final_anwer:
                    final_anwer = "C"
                elif "D" in final_anwer:
                    final_anwer = "D"
                elif "E" in final_anwer:
                    final_anwer = "E"
                else:
                    print(1111)
                    final_anwer = "None"

    return final_anwer


def pad_to_square(img: Image.Image, fill_color=(255, 255, 255)):
    """
    将图像补成正方形，补充的区域为白色。
    fill_color: 背景色，默认为白色
    """
    w, h = img.size
    size = max(w, h)
    
    # 创建一个正方形白底图像
    new_img = Image.new("RGB", (size, size), fill_color)
    
    # 把原图粘贴到新图的左上角 (0, 0) 位置
    new_img.paste(img, ((size - w) // 2, (size - h) // 2))
    
    return new_img


def append_to_csv(csv_path, case_id, label):
    """
    往CSV文件追加一行记录。
    如果文件不存在，会自动写入表头。
    """
    file_exists = os.path.isfile(csv_path)
    
    with open(csv_path, mode='a', newline='') as f:
        writer = csv.writer(f)
        # 如果文件不存在，先写表头
        if not file_exists:
            writer.writerow(['case_id', 'label'])
        # 写入一行数据
        writer.writerow([case_id, label])


def count_tokens(tokenizer, text):
    tokens = tokenizer.encode(text, add_special_tokens=False)
    return len(tokens)


def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    return dot_product / (norm_vec1 * norm_vec2) if norm_vec1 != 0 and norm_vec2 != 0 else 0


def find_top_similar(input_vector, retrieval_dict, top_n=5):
    input_vec = np.array(input_vector)
    similarities = {}
    for case_id, feature_vec in retrieval_dict.items():
        vec = np.array(feature_vec)
        sim = cosine_similarity(input_vec, vec)
        similarities[case_id] = sim
    sorted_similarities = OrderedDict(
        sorted(similarities.items(), key=lambda x: x[1], reverse=True)
    )
    
    return list(sorted_similarities.keys())[:top_n]


def split_5fold(data):
    n = len(data)
    fold_size = n // 5
    remainder = n % 5
    
    folds = []
    start = 0

    for i in range(5):
        end = start + fold_size + (1 if i < remainder else 0)
        folds.append(data[start:end])
        start = end

    result = []
    for i in range(5):
        test_set = folds[i]
        train_set = []
        for j in range(5):
            if j != i:
                train_set.extend(folds[j])
        result.append({'train': train_set, 'test': test_set})
    
    return result


def patient_agent(max_token, temperature, system_role, user_input):
    return _text_chat("PATIENT", max_token, temperature, system_role, user_input)


def critic_agent(max_token, temperature, system_role, user_input):
    return get_critic_api(max_token, temperature, system_role, user_input)


def inference_agent(max_token, temperature, system_role, user_input):
    return _text_chat("INFERENCE", max_token, temperature, system_role, user_input)


def gpt_4o_mini(max_token, temperature, system_role, user_input):
    return closed_source_model(
        max_token, temperature, system_role, user_input,
        model_name=require_env("GPT_4O_MINI_MODEL"),
    )


def gpt_55(max_token, temperature, system_role, user_input):
    return closed_source_model(
        max_token, temperature, system_role, user_input,
        model_name=require_env("GPT_55_MODEL"),
    )


def closed_source_model(max_token, temperature, system_role, user_input, model_name):
    return _text_chat(
        "BASELINE", max_token, temperature, system_role, user_input, model=model_name
    )


def img_api(img_path, user_input) -> str:
    content = [{"type": "text", "text": user_input}]
    if img_path and len(img_path) > 10:
        raise ValueError("A single request supports up to 10 images.")

    for path in img_path or ():
        mime_type, _ = mimetypes.guess_type(path)
        with open(path, "rb") as image:
            image_data = base64.b64encode(image.read()).decode("utf-8")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type or 'image/jpeg'};base64,{image_data}"},
        })

    return chat_completion(
        "VISION",
        [{"role": "user", "content": content}],
        max_tokens=1000,
        temperature=0,
    )
