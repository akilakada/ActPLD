import csv
import os
import re
import ast

BASE = "/google/src/cloud/akadambi/pld/google3/experimental/users/akadambi/pld_project/all updated results"
FRAME_ABLATION_BASE = "/google/src/cloud/akadambi/pld/google3/experimental/users/akadambi/pld_project"

SYNONYMS = {
    "pick up": "pickthisup", "pickup": "pickthisup", "pick_up": "pickthisup",
    "embrace": "hug",
    "stand_up": "standup", "stand up": "standup",
    "sit_down": "sitdown", "sit down": "sitdown", "sits": "sitdown",
    "walking": "walk",
    "run": "jog", "running": "jog",
    "laughing": "laugh", "chuckle": "laugh",
    "lookattheground": "look at the ground",
    "lookattheceiling": "look at the ceiling",
    "lookunderthefoot": "look under the foot",
    "comecloser": "come closer", "come_closer": "come closer",
    "pickthisup": "pick this up",
    "choosewhichone": "choose which one",
    "movethisdown": "move this down",
    "walkaway": "walk away",
    "standup": "stand up",
    "sitdown": "sit down",
    "highfive": "high five", "high_five": "high five",
    "blindmansbluff": "blind mans bluff",
    "zombiemarch": "zombie march",
    "soldiersmarch": "soldiers march",
    "indiandance": "indian dance",
}

FILES = [
    # === SOCIAL INTERACTIONS ===
    ("GPT-4o", "Social", "Label", "Social Interations/GPT-4o/Final_results_LABEL_INTERACTIONS_COT_gpt_4o.csv"),
    ("GPT-4o", "Social", "Intention", "Social Interations/GPT-4o/Final_results_INTENTION_INTERACTIONS_COT_gpt_4o.csv"),
    ("GPT-5", "Social", "Label", "Social Interations/GPT-5/Final_results_LABEL_INTERACTIONS_COT_gpt_5.csv"),
    ("GPT-5", "Social", "Intention", "Social Interations/GPT-5/Final_results_INTENTION_INTERACTIONS_COT_gpt_5.csv"),
    ("Gemini 2.5 Pro", "Social", "Label", "Social Interations/Gemini 2.5/results_LABEL_INTERACTIONS_COT_gemini_2.5_pro.csv"),
    ("Gemini 2.5 Pro", "Social", "Intention", "Social Interations/Gemini 2.5/results_INTENTION_INTERACTIONS_COT_gemini_2.5_pro.csv"),
    ("Gemini 3.1 Pro", "Social", "Label", "FRAME_ABLATION:results_LABEL_COT_gemini3.1_manera_frame_ablation_8frame_indiv.csv"),
    ("Gemini 3.1 Pro", "Social", "Intention", "FRAME_ABLATION:results_INTENTION_COT_gemini3.1_manera_frame_ablation_8frame_indiv.csv"),
    ("Claude Opus-4.1", "Social", "Label", "Social Interations/Claude-Opus/final_benchmark_results_INTERACTION_LABEL_anthropic_claude-opus-4-1.csv"),
    ("Claude Opus-4.1", "Social", "Intention", "Social Interations/Claude-Opus/benchmark_results_INTERACTION_INTENTION_anthropic_claude-opus-4-1.csv"),
    ("Claude Opus-4.7", "Social", "Label", "Social Interations/Opus_4.7/results_LABEL_INTERACTIONS_COT_claude_opus_4_7.csv"),
    ("Claude Opus-4.7", "Social", "Intention", "Social Interations/Opus_4.7/results_INTENTION_INTERACTIONS_COT_claude_opus_4_7.csv"),
    ("Claude Sonnet-4", "Social", "Label", "Social Interations/Claude-Sonnet/final_benchmark_results_INTERACTION_LABEL_anthropic_claude-sonnet-4-20250514.csv"),
    ("Claude Sonnet-4", "Social", "Intention", "Social Interations/Claude-Sonnet/Final_results_INTENTION_INTERACTIONS_COT_claude_sonnet_4_20250514.csv"),
    ("QWEN-2.5-VL-72B", "Social", "Label", "Social Interations/Qwen/final_benchmark_results_INTERACTION_LABEL_qwen_qwen2.5-vl-72b-instruct.csv"),
    ("QWEN-2.5-VL-72B", "Social", "Intention", "Social Interations/Qwen/Final_results_INTENTION_INTERACTIONS_COT_qwen2.5_vl_72b_instruct.csv"),

    # === SINGLE ACTOR (CMU) ===
    ("GPT-4o", "Single", "Label", "Single/GPT-4o/benchmark_results_SINGLE_LABEL_openai_gpt-4o.csv"),
    ("GPT-4o", "Single", "Intention", "Single/GPT-4o/benchmark_results_SINGLE_INTENTION_openai_gpt-4o.csv"),
    ("GPT-5", "Single", "Label", "Single/GPT-5/Final_results_SINGLE_LABEL_COT_gpt_5.csv"),
    ("GPT-5", "Single", "Intention", "Single/GPT-5/benchmark_results_SINGLE_INTENTION_openai_gpt-5.csv"),
    ("Gemini 2.5 Pro", "Single", "Label", "Single/Gemini 2.5/results_CMU_COT_label_gemini_2.5_pro.csv"),
    ("Gemini 2.5 Pro", "Single", "Intention", "Single/Gemini 2.5/results_CMU_INTENTION_COT_gemini_2.5_pro.csv"),
    ("Gemini 3.1 Pro", "Single", "Label", "FRAME_ABLATION:results_LABEL_COT_gemini3.1_cmu_frame_ablation_8frame_indiv.csv"),
    ("Gemini 3.1 Pro", "Single", "Intention", "FRAME_ABLATION:results_INTENTION_COT_gemini3.1_cmu_frame_ablation_8frame_indiv.csv"),
    ("Claude Opus-4.1", "Single", "Label", "Single/Opus_4.1/benchmark_results_SINGLE_LABEL_anthropic_claude-opus-4-1.csv"),
    ("Claude Opus-4.1", "Single", "Intention", "Single/Opus_4.1/Final_results_SINGLE_INTENTION_COT_claude_opus_4_1.csv"),
    ("Claude Opus-4.7", "Single", "Label", "Single/Opus_4.7/results_CMU_label_COT_claude_opus_4_7.csv"),
    ("Claude Opus-4.7", "Single", "Intention", "Single/Opus_4.7/results_CMU_intention_COT_claude_opus_4_7.csv"),
    ("Claude Sonnet-4", "Single", "Label", "Single/Claude Sonnet/benchmark_results_SINGLE_LABEL_anthropic_claude-sonnet-4-20250514.csv"),
    ("Claude Sonnet-4", "Single", "Intention", "Single/Claude Sonnet/benchmark_results_SINGLE_INTENTION_anthropic_claude-sonnet-4-20250514.csv"),
    ("QWEN-2.5-VL-72B", "Single", "Label", "Single/Qwen 2.5/Final_results_SINGLE_LABEL_COT_qwen2.5_vl_72b_instruct.csv"),
    ("QWEN-2.5-VL-72B", "Single", "Intention", "Single/Qwen 2.5/Final_results_SINGLE_INTENTION_COT_qwen2.5_vl_72b_instruct.csv"),
]

def n(s):
    s = s.strip().lower().replace("_", " ").replace("-", " ")
    return SYNONYMS.get(s, s)

def parse_answer_tag(response, choices):
    m = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL | re.IGNORECASE)
    if not m:
        return None
    content = m.group(1).strip()
    if content.isdigit():
        idx = int(content) - 1
        if 0 <= idx < len(choices):
            return choices[idx]
        return None
    numbered = re.match(r"^\d+[.\s:]+(.+)$", content)
    if numbered:
        content = numbered.group(1).strip()
    return content

def get_choices(choices_str):
    if not choices_str: return []
    try:
        if choices_str.startswith("[") and choices_str.endswith("]"):
            return ast.literal_eval(choices_str)
        return [c.strip() for c in choices_str.split(",") if c.strip()]
    except:
        return [c.strip() for c in choices_str.split(",") if c.strip()]

results = {}

for model, dataset, task, relpath in FILES:
    if relpath.startswith("FRAME_ABLATION:"):
        fname = relpath[len("FRAME_ABLATION:"):]
        path = os.path.join(FRAME_ABLATION_BASE, fname)
    else:
        path = os.path.join(BASE, relpath)
        
    path = path.replace(".csv", "_desc_scored.csv")
    
    if not os.path.exists(path):
        print(f"Skipping {model} {dataset} {task}: File not found at {path}")
        continue
        
    total = 0
    correct_3afc = 0
    correct_desc = 0
    
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            true_label = row.get("true_label", "").strip()
            response = row.get("response", "").strip()
            choices = get_choices(row.get("choices", ""))
            desc_match = int(row.get("desc_match", 0))
            
            # 3AFC (Exact Match) calculation
            ans_resolved = parse_answer_tag(response, choices)
            if ans_resolved is None:
                ans_resolved = row.get("predicted_label", "").strip()
                
            if n(true_label) == n(ans_resolved):
                correct_3afc += 1
                
            # Desc Match calculation (from file)
            correct_desc += desc_match
            total += 1
            
    acc_3afc = (correct_3afc / total * 100) if total > 0 else 0
    acc_desc = (correct_desc / total * 100) if total > 0 else 0
    
    if model not in results:
        results[model] = {}
    results[model][f"{dataset}_{task}_3afc"] = acc_3afc
    results[model][f"{dataset}_{task}_desc"] = acc_desc

# Print Master Table
print("\n\n")
print("MASTER TABLE: 3AFC vs Description Match")
print("-" * 110)
print(f"{'Model':<20} | {'Soc Lbl 3AFC':>12} {'Soc Lbl Desc':>12} | {'Soc Int 3AFC':>12} {'Soc Int Desc':>12} | {'Sng Lbl 3AFC':>12} {'Sng Lbl Desc':>12} | {'Sng Int 3AFC':>12} {'Sng Int Desc':>12} |")
print("-" * 110)

for model in sorted(results.keys()):
    res = results[model]
    
    def fmt(v):
        return f"{v:.1f}%" if isinstance(v, float) else "N/A"
        
    sl_3 = fmt(res.get("Social_Label_3afc", "N/A"))
    sl_d = fmt(res.get("Social_Label_desc", "N/A"))
    si_3 = fmt(res.get("Social_Intention_3afc", "N/A"))
    si_d = fmt(res.get("Social_Intention_desc", "N/A"))
    snl_3 = fmt(res.get("Single_Label_3afc", "N/A"))
    snl_d = fmt(res.get("Single_Label_desc", "N/A"))
    sni_3 = fmt(res.get("Single_Intention_3afc", "N/A"))
    sni_d = fmt(res.get("Single_Intention_desc", "N/A"))
    
    print(f"{model:<20} | {sl_3:>12} {sl_d:>12} | {si_3:>12} {si_d:>12} | {snl_3:>12} {snl_d:>12} | {sni_3:>12} {sni_d:>12} |")
print("-" * 110)
