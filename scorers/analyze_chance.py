import csv
import os
import re
import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from absl import app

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
    if not m: return None
    content = m.group(1).strip()
    if content.isdigit():
        idx = int(content) - 1
        if 0 <= idx < len(choices): return choices[idx]
        return None
    numbered = re.match(r"^\d+[.\s:]+(.+)$", content)
    if numbered: content = numbered.group(1).strip()
    return content

def get_choices(choices_str):
    if not choices_str: return []
    try:
        if choices_str.startswith("[") and choices_str.endswith("]"):
            return ast.literal_eval(choices_str)
        return [c.strip() for c in choices_str.split(",") if c.strip()]
    except:
        return [c.strip() for c in choices_str.split(",") if c.strip()]

def load_data():
    data = {"Single": {}, "Social": {}}
    
    for model, dataset, task, relpath in FILES:
        if relpath.startswith("FRAME_ABLATION:"):
            fname = relpath[len("FRAME_ABLATION:"):]
            path = os.path.join(FRAME_ABLATION_BASE, fname)
        else:
            path = os.path.join(BASE, relpath)
            
        path = path.replace(".csv", "_desc_scored.csv")
        
        if not os.path.exists(path):
            print(f"File not found: {path}")
            continue
            
        if model not in data[dataset]:
            data[dataset][model] = {}
            
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                vid = row.get("video_name", "").strip()
                true_label = row.get("true_label", "").strip()
                response = row.get("response", "").strip()
                choices = get_choices(row.get("choices", ""))
                desc_match = int(row.get("desc_match", 0))
                
                ans_resolved = parse_answer_tag(response, choices)
                if ans_resolved is None:
                    ans_resolved = row.get("predicted_label", "").strip()
                    
                is_correct_3afc = 1 if n(true_label) == n(ans_resolved) else 0
                
                if vid not in data[dataset][model]:
                    data[dataset][model][vid] = {}
                data[dataset][model][vid][task] = {'3afc': is_correct_3afc, 'desc': desc_match}
                
    return data

def main(argv):
    model_data = load_data()
    
    chance_level = 0.3333
    results_records = []
    
    for dataset in ["Single", "Social"]:
        models = sorted(list(model_data[dataset].keys()))
        
        for m in models:
            scores = []
            for vid in model_data[dataset][m]:
                for task in ['Label', 'Intention']:
                    if task in model_data[dataset][m][vid]:
                        s = model_data[dataset][m][vid][task]
                        avg_s = (s['3afc'] + s['desc']) / 2.0
                        scores.append(avg_s)
                        
            if not scores: continue
            
            mean_acc = np.mean(scores) * 100
            se = stats.sem(scores) * 100
            t_stat, p_val = stats.ttest_1samp(scores, chance_level)
            
            ci = stats.t.interval(0.95, len(scores)-1, loc=np.mean(scores), scale=stats.sem(scores))
            ci_low = ci[0] * 100
            ci_high = ci[1] * 100
            
            results_records.append({
                'Dataset': dataset,
                'Model': m,
                'Accuracy': mean_acc,
                'SEM': se,
                't-stat': t_stat,
                'p-val': p_val,
                'CI_Low': ci_low,
                'CI_High': ci_high,
                'N': len(scores)
            })

    results_df = pd.DataFrame(results_records)
    
    # Print Table
    print(f"{'Dataset':<10} | {'Model':<16} | {'Accuracy':>8} | {'t-stat':>8} | {'p-val':>8} | {'95% CI':<20}")
    print("-" * 80)
    for index, row in results_df.iterrows():
        ci_str = f"[{row['CI_Low']:.1f}, {row['CI_High']:.1f}]"
        print(f"{row['Dataset']:<10} | {row['Model']:<16} | {row['Accuracy']:>7.2f}% | {row['t-stat']:>8.3f} | {row['p-val']:>8.4f} | {ci_str:<20}")

    # Plotting using pandas plot.barh for safety
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharey=True)
    
    titles = {
        "Single": "Single Actor",
        "Social": "Social Interaction"
    }
    
    for i, dataset in enumerate(["Single", "Social"]):
        ax = axes[i]
        sub_df = results_df[results_df['Dataset'] == dataset].sort_values('Accuracy', ascending=True)
        
        # Use pandas barh which handles labels automatically and correctly
        sub_df.plot.barh(x='Model', y='Accuracy', xerr='SEM', ax=ax, color='#1a73e8', edgecolor='black', capsize=5, legend=False)
        
        ax.set_xlabel('Accuracy (%)', fontweight='bold')
        ax.set_ylabel('') # Remove default 'Model' ylabel
        ax.set_title(f'{titles[dataset]} Performance', fontweight='bold', fontsize=14)
        ax.axvline(x=33.33, color='red', linestyle='--', label='Chance (33.33%)')
        ax.legend()
        ax.grid(axis='x', linestyle=':', alpha=0.6)
        
        # Set bold font for y-axis tick labels
        ax.set_yticklabels(sub_df['Model'], fontweight='bold')
        
        # Add values on bars
        for j in range(len(sub_df)):
            row = sub_df.iloc[j]
            width = row['Accuracy']
            label = f'{width:.1f}%'
            
            p = row['p-val']
            if p < 0.05 and width > 33.33:
                if p < 0.001:
                    label += '***'
                elif p < 0.01:
                    label += '**'
                else:
                    label += '*'
            
            # Place text past the error bar to avoid overlap
            text_x = width + row['SEM'] + 1
            ax.text(text_x, j, label, 
                    ha='left', va='center', fontweight='bold', fontsize=10)

    plt.suptitle('Model Performance vs 33.33% Chance Level', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plot_path = "/google/src/cloud/akadambi/pld/google3/experimental/users/akadambi/pld_project/performance_vs_chance.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved plot to {plot_path}")
    plt.close()

    # APA Style Summary
    print("\n=== APA Style Summary ===")
    for dataset in ["Single", "Social"]:
        print(f"\nFor the {titles[dataset]} condition:")
        sub_df = results_df[results_df['Dataset'] == dataset]
        for index, row in sub_df.iterrows():
            sig_str = "significantly above" if row['p-val'] < 0.05 and row['Accuracy'] > 33.33 else "not significantly different from"
            print(f"  {row['Model']} achieved an accuracy of {row['Accuracy']:.2f}% (95% CI [{row['CI_Low']:.2f}%, {row['CI_High']:.2f}%]), which is {sig_str} chance level (33.33%), t({row['N']-1}) = {row['t-stat']:.2f}, p = {row['p-val']:.4f}.")

if __name__ == "__main__":
    app.run(main)
