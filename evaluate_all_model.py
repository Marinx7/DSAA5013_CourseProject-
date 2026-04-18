#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import json
import os
import gc
import re
import pandas as pd
import torch
from datasets import load_from_disk  # 针对本地 Arrow 格式
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

# ================= 1. 全局配置区 =================
# 测试集所在的目录（包含 .arrow 和 dataset_info.json）
INPUT_FILE = "data/go_emotions_single/test"

# LoRA 权重的存放父目录
CHECKPOINTS_ROOT = "/home/chr/workspace/peft_lora/checkpoints"

# 输出报告路径
REPORT_CSV_OUTPUT = "result/full_ablation_study.csv"
REPORT_JSON_OUTPUT = "result/full_ablation_study.json"

# vLLM 资源配置
GPU_UTILIZATION = 0.8  # 显存占用率
MAX_LORA_RANK = 32     # 支持的最大 LoRA Rank

# ================= 2. 情绪标签与 Prompt =================
EMOTION_LABELS = {
    0: "admiration", 1: "amusement", 2: "anger", 3: "annoyance", 4: "approval",
    5: "caring", 6: "confusion", 7: "curiosity", 8: "desire", 9: "disappointment",
    10: "disapproval", 11: "disgust", 12: "embarrassment", 13: "excitement", 14: "fear",
    15: "gratitude", 16: "grief", 17: "joy", 18: "love", 19: "nervousness",
    20: "optimism", 21: "pride", 22: "realization", 23: "relief", 24: "remorse",
    25: "sadness", 26: "surprise", 27: "neutral"
}
ALL_EMOTIONS = ", ".join([f"{k}: {v}" for k, v in EMOTION_LABELS.items()])

PROMPT_TEMPLATE = """Classify the primary emotion of the following text as exactly one word.
Choose one from: {all_emotions}

Text: {text}

Answer as below:
answer: <emotion>"""

# ================= 3. 核心辅助函数 =================

def parse_emotion(response):
    """
    鲁棒的标签提取逻辑：从模型生成的文本中提取正确的情绪标签
    """
    response_lower = response.lower()
    
    # 尝试匹配 "answer: <label>" 格式
    if "answer:" in response_lower:
        matches = []
        for line in response.split('\n'):
            line_lower = line.lower().strip()
            if "answer:" in line_lower:
                parts = line_lower.split("answer:", 1)
                if len(parts) > 1 and parts[1].strip():
                    # 提取第一个单词并去掉标点
                    emotion_text = parts[1].strip().split()[0].rstrip('.,;:!?）)')
                    for label_id, label_name in EMOTION_LABELS.items():
                        if label_name == emotion_text:
                            matches.append(label_name)
                            break
        if matches:
            return matches[-1]
    
    # 如果没按格式回答，直接在全文中搜索关键词
    for label_name in reversed(list(EMOTION_LABELS.values())):
        if label_name in response_lower:
            return label_name
            
    return None

def scan_experiments(root_dir):
    """
    扫描所有实验文件夹，并按 Base Model 分组，保留完整的排序信息
    """
    experiments = {"Qwen/Qwen3-1.7B": [], "Qwen/Qwen3-4B": []}
    
    if not os.path.exists(root_dir):
        print(f"❌ 警告: 找不到目录 {root_dir}")
        return experiments

    for folder_name in os.listdir(root_dir):
        full_path = os.path.join(root_dir, folder_name)
        if not os.path.isdir(full_path):
            continue
            
        # 根据文件夹名自动分配 Base Model
        if "1.7B" in folder_name:
            base_model = "Qwen/Qwen3-1.7B"
        elif "4B" in folder_name:
            base_model = "Qwen/Qwen3-4B"
        else:
            continue
            
        # 扫描该实验路径下的所有 checkpoint 和 final_model
        checkpoints = []
        for ckpt in os.listdir(full_path):
            ckpt_path = os.path.join(full_path, ckpt)
            if not os.path.isdir(ckpt_path):
                continue
            
            # 验证是否为有效的适配器目录
            if not os.path.exists(os.path.join(ckpt_path, "adapter_config.json")):
                continue
                
            if ckpt.startswith("checkpoint-"):
                try:
                    step = int(ckpt.split("-")[-1])
                    checkpoints.append({"name": f"Step-{step}", "path": ckpt_path, "sort_key": step})
                except:
                    continue
            elif ckpt == "final_model":
                checkpoints.append({"name": "Final Model", "path": ckpt_path, "sort_key": 9999999})
        
        # 按步数排序，确保报告逻辑清晰
        checkpoints.sort(key=lambda x: x["sort_key"])
        
        if checkpoints:
            experiments[base_model].append({
                "exp_name": folder_name,
                "checkpoints": checkpoints
            })
            
    return experiments

def clear_vram():
    """
    彻底清空显存，确保在切换模型（1.7B -> 4B）时不发生 OOM
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# ================= 4. 核心评估流程 =================

def main():
    # 4.1 数据集载入
    print(f"📦 1. 正在加载本地 Arrow 数据集: {INPUT_FILE}")
    try:
        dataset = load_from_disk(INPUT_FILE)
    except Exception as e:
        print(f"❌ 错误: 无法加载数据集。详情: {e}")
        return

    total_data = len(dataset)
    print(f"✅ 成功加载 {total_data} 条测试数据。")
    
    # 构造测试提示语和真实标签
    # 根据 test.py 结果，字段名使用 'text' 和 'label'
    prompts = [PROMPT_TEMPLATE.format(all_emotions=ALL_EMOTIONS, text=item["text"]) for item in dataset]
    true_labels_list = [item["label"] for item in dataset]
    
    sampling_params = SamplingParams(temperature=0.1, max_tokens=32)
    
    # 4.2 扫描实验目录
    print("🔍 2. 正在扫描 Checkpoint 目录并进行分组...")
    grouped_exps = scan_experiments(CHECKPOINTS_ROOT)
    
    results_summary = []
    lora_id_counter = 1 # vLLM 内部 LoRA 唯一 ID

    print("\n" + "="*60)
    print("🎯 3. 开始自动化全量评估任务")
    print("="*60)

    # 4.3 遍历基础模型组
    for base_model, exps in grouped_exps.items():
        if not exps:
            continue
            
        print(f"\n🚀 >>> [载入模型] {base_model} <<<")
        try:
            llm = LLM(
                model=base_model, 
                enable_lora=True, 
                max_lora_rank=MAX_LORA_RANK,
                max_model_len=2048, 
                gpu_memory_utilization=GPU_UTILIZATION,
                trust_remote_code=True
            )
        except Exception as e:
            print(f"❌ 无法启动 vLLM 加载 {base_model}: {e}")
            continue
        
        # --- 子任务 A: 测试 Base Model (作为基准对照) ---
        print(f"\n▶️ [基准测试] 原始模型 (Zero-shot)")
        t0 = time.time()
        
        # lora_request=None 运行原始模型
        outputs = llm.generate(prompts, sampling_params, lora_request=None)
        
        correct, parsing_errors = 0, 0
        for i, output in enumerate(outputs):
            gen_text = output.outputs[0].text
            pred_emotion = parse_emotion(gen_text)
            true_emotion_name = EMOTION_LABELS[true_labels_list[i]]
            
            if pred_emotion == true_emotion_name:
                correct += 1
            elif pred_emotion is None:
                parsing_errors += 1
                
        acc = (correct / total_data) * 100
        elapsed = time.time() - t0
        print(f"✅ Base 完成! 准确率: {acc:.2f}% | 格式错误: {parsing_errors} | 耗时: {elapsed:.1f}s")
        
        results_summary.append({
            "Base Model": base_model.split("/")[-1],
            "Experiment": "ORIGINAL_BASE",
            "Checkpoint": "None",
            "Accuracy (%)": round(acc, 2),
            "Correct": correct,
            "Incorrect": total_data - correct - parsing_errors,
            "Parsing Errors": parsing_errors,
            "Total Samples": total_data,
            "Time (s)": round(elapsed, 1)
        })

        # --- 子任务 B: 遍历该模型下的所有 LoRA 实验 ---
        for exp in exps:
            exp_folder_name = exp["exp_name"]
            
            for ckpt in exp["checkpoints"]:
                ckpt_name = ckpt["name"]
                ckpt_path = ckpt["path"]
                full_test_name = f"{exp_folder_name} | {ckpt_name}"
                
                print(f"\n▶️ [LoRA 测试] {full_test_name}")
                t1 = time.time()
                
                try:
                    # 使用 LoRARequest 动态加载适配器
                    lora_req = LoRARequest(str(lora_id_counter), lora_id_counter, ckpt_path)
                    outputs = llm.generate(prompts, sampling_params, lora_request=lora_req)
                    lora_id_counter += 1
                    
                    correct, parsing_errors = 0, 0
                    for i, output in enumerate(outputs):
                        pred_emotion = parse_emotion(output.outputs[0].text)
                        true_emotion_name = EMOTION_LABELS[true_labels_list[i]]
                        
                        if pred_emotion == true_emotion_name:
                            correct += 1
                        elif pred_emotion is None:
                            parsing_errors += 1
                            
                    acc = (correct / total_data) * 100
                    elapsed_ckpt = time.time() - t1
                    print(f"✅ 完成! 准确率: {acc:.2f}% | 耗时: {elapsed_ckpt:.1f}s")
                    
                    results_summary.append({
                        "Base Model": base_model.split("/")[-1],
                        "Experiment": exp_folder_name,
                        "Checkpoint": ckpt_name,
                        "Accuracy (%)": round(acc, 2),
                        "Correct": correct,
                        "Incorrect": total_data - correct - parsing_errors,
                        "Parsing Errors": parsing_errors,
                        "Total Samples": total_data,
                        "Time (s)": round(elapsed_ckpt, 1)
                    })
                    
                except Exception as e:
                    print(f"❌ 测试 Checkpoint 失败: {e}")

        # 切换基础模型前清空显存
        print(f"\n🧹 正在卸载 {base_model} 并彻底释放显存...")
        del llm
        clear_vram()
        time.sleep(3) # 给驱动一点缓冲时间

    # ================= 5. 保存并输出报告 =================
    print("\n" + "="*60)
    print("📊 4. 实验报告生成完毕")
    print("="*60)
    
    os.makedirs(os.path.dirname(REPORT_CSV_OUTPUT), exist_ok=True)
    
    # 保存 CSV
    df = pd.DataFrame(results_summary)
    df.to_csv(REPORT_CSV_OUTPUT, index=False)
    
    # 保存 JSON (包含更完整的信息)
    with open(REPORT_JSON_OUTPUT, "w", encoding="utf-8") as f:
        json.dump(results_summary, f, ensure_ascii=False, indent=2)
    
    # 打印最终摘要表格
    print(df.to_string(index=False))
    print(f"\n📁 详细 CSV 报告已保存: {REPORT_CSV_OUTPUT}")
    print(f"📁 详细 JSON 报告已保存: {REPORT_JSON_OUTPUT}")

if __name__ == "__main__":
    main()