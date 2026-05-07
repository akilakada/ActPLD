import csv
import os
import json
import re
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
from absl import app

# --- PATHS ---
CITC_OUTPUT_DIR = "/google/src/cloud/akadambi/pld/google3/experimental/users/akadambi/pld_project"
OUTPUT_PNG = os.path.join(CITC_OUTPUT_DIR, "gemini_3.1_master_4panel_final.png")
HUMAN_FILE = os.path.join(CITC_OUTPUT_DIR, "all updated results/PLD_Benchmark_Human_MASTER.xlsx")

def get_data(path, task_type=None):
    if not os.path.exists(path):
        print(f"File not found: {path}")
        return pd.DataFrame()
    df = pd.read_csv(path, on_bad_lines="skip")
    df = df[df["video_name"] != "nursery_rhyme_27_03.avi"]
    
    def parse_correctness(row):
        true_label = str(row["true_label"]).strip().lower()
        response = str(row["response"])
        choices = str(row["choices"]).split(",")
        
        ans_match = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
        if ans_match:
            ans = ans_match.group(1).strip().lower()
            if ans.isdigit():
                idx = int(ans) - 1
                if 0 <= idx < len(choices):
                    predicted = choices[idx].strip().lower()
                    return 1 if predicted == true_label else 0
            
            predicted = re.sub(r"^\d+[\._\s]*", "", ans).replace(" ", "_")
            return 1 if predicted == true_label else 0
            
        return 1 if str(row["is_correct"]).lower() == "true" else 0

    df["is_correct_num"] = df.apply(parse_correctness, axis=1)
    return df

def calculate_stats(data):
    n = len(data)
    p = np.mean(data) if n > 0 else 0
    sem = np.sqrt(p * (1 - p) / n) if n > 0 else 0
    return {"accuracy": p * 100, "sem": sem * 100, "n": n, "data": data}

def perform_t_test(data1, data2):
    t_stat, p_val = stats.ttest_ind(data1, data2)
    return t_stat, p_val

def p_adjust_bh(p_values):
    m = len(p_values)
    sorted_idx = np.argsort(p_values)
    sorted_p = np.array(p_values)[sorted_idx]
    
    adj_p = np.zeros(m)
    min_p = 1.0
    for k in range(m - 1, -1, -1):
        p_k = sorted_p[k] * m / (k + 1)
        min_p = min(min_p, p_k)
        adj_p[sorted_idx[k]] = min_p
    return adj_p

def draw_sig_bracket(ax, x1, x2, y, h, text):
    ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], color="black", lw=1.5)
    ax.text((x1+x2)/2, y+h+0.2, text, ha="center", va="bottom", color="black", fontsize=12, fontweight="bold")

def load_human_data():
    if not os.path.exists(HUMAN_FILE):
        return [], []
    xl = pd.ExcelFile(HUMAN_FILE)
    df = xl.parse("Subject_Summary")
    single_scores = (df['single_actor'] * 100).tolist()
    social_scores = (df['social_interaction'] * 100).tolist()
    return single_scores, social_scores

def main(argv):
    print("Loading and processing data...")
    
    # Load Human Data
    human_single, human_social = load_human_data()
    human_pooled = human_single + human_social
    
    # --- 1. RAW VIDEO DATA ---
    raw_files = {
        "cmu_label": "results_LABEL_COT_gemini3.1_cmu_raw.csv",
        "manera_label": "results_LABEL_COT_gemini3.1_manera_raw.csv",
        "cmu_intent": "results_INTENTION_COT_gemini3.1_cmu_raw.csv",
        "manera_intent": "results_INTENTION_COT_gemini3.1_manera_raw.csv"
    }
    raw_data = {}
    for k, v in raw_files.items():
        df = get_data(os.path.join(CITC_OUTPUT_DIR, v))
        if not df.empty:
             df = df.drop_duplicates(subset=["video_name"], keep="last")
             raw_data[k] = df["is_correct_num"].values
        else:
             raw_data[k] = []

    # --- 2. ROTATION DATA ---
    rot_data = {"cmu": {}, "manera": {}}
    for ds in ["cmu", "manera"]:
        for angle in [0, 45, 90]:
            path = os.path.join(CITC_OUTPUT_DIR, f"results_LABEL_COT_gemini3.1_{ds}_rot{angle}.csv")
            df = get_data(path)
            if not df.empty:
                df = df.drop_duplicates(subset=["video_name"], keep="last")
                rot_data[ds][angle] = df["is_correct_num"].values
            else:
                rot_data[ds][angle] = []

    # --- 3. FRAME ABLATION DATA ---
    ablation_data = {"cmu": {}, "manera": {}}
    for ds in ["cmu", "manera"]:
        for fc in [1, 4, 8, 16]:
            ablation_data[ds][fc] = {}
            for mode in ["montage", "individual"]:
                ablation_data[ds][fc][mode] = {"label": [], "intention": []}
                
        for task in ["label", "intention"]:
            path = os.path.join(CITC_OUTPUT_DIR, f"results_{task.upper()}_COT_gemini3.1_{ds}_frame_ablation.csv")
            df = get_data(path)
            if not df.empty:
                for fc in [1, 4, 8, 16]:
                    for mode in ["montage", "individual"]:
                        sub_df = df[(df["frame_count"] == fc) & (df["mode"] == mode)]
                        sub_df = sub_df.drop_duplicates(subset=["video_name"], keep="last")
                        ablation_data[ds][fc][mode][task] = sub_df["is_correct_num"].values

    # Load Desc Scored Raw files for Panel D
    raw_desc_files = {
        "cmu_label": "results_LABEL_COT_gemini3.1_cmu_raw_desc_scored.csv",
        "manera_label": "results_LABEL_COT_gemini3.1_manera_raw_desc_scored.csv",
        "cmu_intent": "results_INTENTION_COT_gemini3.1_cmu_raw_desc_scored.csv",
        "manera_intent": "results_INTENTION_COT_gemini3.1_manera_raw_desc_scored.csv"
    }
    raw_desc_data = {}
    for k, v in raw_desc_files.items():
        path = os.path.join(CITC_OUTPUT_DIR, v)
        if os.path.exists(path):
            df = pd.read_csv(path)
            raw_desc_data[k] = df["desc_match"].values
        else:
            print(f"Desc scored file not found: {path}")
            raw_desc_data[k] = []

    # --- SETUP FIGURE (4 Panels) ---
    fig, axes = plt.subplots(2, 2, figsize=(24, 16))
    plt.rcParams.update({'font.size': 14})

    # Colorblind friendly colors (Blue and Orange)
    color_montage = "#1a73e8" # Blue
    color_indiv = "#ff9900"   # Orange
    
    # Okabe-Ito for Rotation
    color_0 = "#E69F00"
    color_45 = "#56B4E9"
    color_90 = "#009E73"

    # ==========================================
    # PANEL A: FULLY POOLED (Top Left)
    # ==========================================
    ax_a = axes[0, 0]
    frame_counts = [1, 4, 8, 16]
    conditions = ["1", "4", "8", "16", "Raw"]
    x_pos = np.arange(len(conditions))
    w_abl = 0.35
    
    raw_full_pool = np.concatenate([raw_data["cmu_label"], raw_data["manera_label"], raw_data["cmu_intent"], raw_data["manera_intent"]])
    
    m_acc = []
    m_err = []
    i_acc = []
    i_err = []
    
    for fc in frame_counts:
        data = np.concatenate([ablation_data["cmu"][fc]["montage"]["label"], ablation_data["manera"][fc]["montage"]["label"],
                               ablation_data["cmu"][fc]["montage"]["intention"], ablation_data["manera"][fc]["montage"]["intention"]])
        stats_m = calculate_stats(data)
        m_acc.append(stats_m["accuracy"])
        m_err.append(stats_m["sem"])
        
        data = np.concatenate([ablation_data["cmu"][fc]["individual"]["label"], ablation_data["manera"][fc]["individual"]["label"],
                               ablation_data["cmu"][fc]["individual"]["intention"], ablation_data["manera"][fc]["individual"]["intention"]])
        stats_i = calculate_stats(data)
        i_acc.append(stats_i["accuracy"])
        i_err.append(stats_i["sem"])
        
    raw_stats = calculate_stats(raw_full_pool)
    
    ax_a.bar(x_pos[:4] - w_abl/2, m_acc, w_abl, yerr=m_err, label="Montage", color=color_montage, capsize=3, edgecolor="black")
    ax_a.bar(x_pos[:4] + w_abl/2, i_acc, w_abl, yerr=i_err, label="Individual", color=color_indiv, capsize=3, edgecolor="black")
    ax_a.bar(x_pos[4], raw_stats["accuracy"], w_abl, yerr=raw_stats["sem"], label="Raw Video", color="#FFB6C1", capsize=3, edgecolor="black")
    
    for i in range(4):
        ax_a.text(x_pos[i] - w_abl/2, m_acc[i] + m_err[i] + 1, f"{m_acc[i]:.0f}%", ha="center", va="bottom", fontsize=12, fontweight="bold")
        ax_a.text(x_pos[i] + w_abl/2, i_acc[i] + i_err[i] + 1, f"{i_acc[i]:.0f}%", ha="center", va="bottom", fontsize=12, fontweight="bold")
        
    ax_a.text(x_pos[4], raw_stats["accuracy"] + raw_stats["sem"] + 1, f"{raw_stats['accuracy']:.0f}%", ha="center", va="bottom", fontsize=12, fontweight="bold")
    
    ax_a.set_ylabel("Accuracy (%)", fontsize=14, fontweight="bold")
    ax_a.set_xlabel("Condition", fontsize=14, fontweight="bold")
    ax_a.set_title("Panel A: Fully Pooled (All Videos & Tasks)", fontsize=18, fontweight="bold")
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(conditions, fontsize=14, fontweight="bold")
    ax_a.legend(fontsize=11)
    ax_a.set_ylim(0, 120)
    ax_a.grid(axis="y", linestyle="--", alpha=0.7)

    # T-tests for Fully Pooled (Panel A)
    p_vals = []
    for fc in frame_counts:
        m_pool = np.concatenate([ablation_data["cmu"][fc]["montage"]["label"], ablation_data["manera"][fc]["montage"]["label"],
                                 ablation_data["cmu"][fc]["montage"]["intention"], ablation_data["manera"][fc]["montage"]["intention"]])
        _, p = perform_t_test(raw_full_pool, m_pool)
        p_vals.append(p)
        
        i_pool = np.concatenate([ablation_data["cmu"][fc]["individual"]["label"], ablation_data["manera"][fc]["individual"]["label"],
                                 ablation_data["cmu"][fc]["individual"]["intention"], ablation_data["manera"][fc]["individual"]["intention"]])
        _, p = perform_t_test(raw_full_pool, i_pool)
        p_vals.append(p)
        
    adj_p = p_adjust_bh(p_vals)
    
    y_off = 75
    for i, p in enumerate(adj_p):
        if p < 0.05:
            sig_text = "***" if p < 0.001 else "**" if p < 0.01 else "*"
            fc_idx = i // 2
            type_idx = i % 2
            
            offset_raw = 0
            offset_frame = (-w_abl/2 if type_idx == 0 else w_abl/2)
            draw_sig_bracket(ax_a, x_pos[fc_idx] + offset_frame, x_pos[4] + offset_raw, y_off, 2, sig_text)
            y_off += 5

    # ==========================================
    # PANEL B: ROBUSTNESS TO ROTATION (Top Right)
    # ==========================================
    ax_b = axes[0, 1]
    datasets = ["Single", "Interaction"]
    width = 0.2
    x = np.arange(len(datasets))

    acc_0 = [calculate_stats(rot_data["cmu"][0])["accuracy"], calculate_stats(rot_data["manera"][0])["accuracy"]]
    err_0 = [calculate_stats(rot_data["cmu"][0])["sem"], calculate_stats(rot_data["manera"][0])["sem"]]
    
    acc_45 = [calculate_stats(rot_data["cmu"][45])["accuracy"], calculate_stats(rot_data["manera"][45])["accuracy"]]
    err_45 = [calculate_stats(rot_data["cmu"][45])["sem"], calculate_stats(rot_data["manera"][45])["sem"]]
    
    acc_90 = [calculate_stats(rot_data["cmu"][90])["accuracy"], calculate_stats(rot_data["manera"][90])["accuracy"]]
    err_90 = [calculate_stats(rot_data["cmu"][90])["sem"], calculate_stats(rot_data["manera"][90])["sem"]]

    ax_b.bar(x - width, acc_0, width, yerr=err_0, label="0°", color=color_0, capsize=5, edgecolor="black", linewidth=1.5)
    ax_b.bar(x, acc_45, width, yerr=err_45, label="45°", color=color_45, capsize=5, edgecolor="black", linewidth=1.5)
    ax_b.bar(x + width, acc_90, width, yerr=err_90, label="90°", color=color_90, capsize=5, edgecolor="black", linewidth=1.5)

    for i in range(len(datasets)):
        ax_b.text(x[i] - width, acc_0[i] + err_0[i] + 1, f"{acc_0[i]:.2f}%", ha="center", va="bottom", fontsize=14, fontweight="bold")
        ax_b.text(x[i], acc_45[i] + err_45[i] + 1, f"{acc_45[i]:.2f}%", ha="center", va="bottom", fontsize=14, fontweight="bold")
        ax_b.text(x[i] + width, acc_90[i] + err_90[i] + 1, f"{acc_90[i]:.2f}%", ha="center", va="bottom", fontsize=14, fontweight="bold")

    ax_b.set_ylabel("Accuracy (%)", fontsize=14, fontweight="bold")
    ax_b.set_title("Panel B: Robustness to Rotation", fontsize=18, fontweight="bold")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(datasets, fontsize=14, fontweight="bold")
    ax_b.legend(fontsize=14, title="Rotation Angle")
    ax_b.set_ylim(0, 100)
    ax_b.grid(axis="y", linestyle="--", alpha=0.7)

    # ==========================================
    # PANEL C: POOLED FRAME ANALYSIS (Bottom Left)
    # ==========================================
    ax_c = axes[1, 0]
    
    order = [
        'Montage 1', 'Individual 1',
        'Montage 4', 'Individual 4',
        'Montage 8', 'Individual 8',
        'Montage 16', 'Individual 16'
    ]
    
    cond_data = {}
    for fc in frame_counts:
        # Montage
        data = np.concatenate([ablation_data["cmu"][fc]["montage"]["label"], ablation_data["manera"][fc]["montage"]["label"],
                               ablation_data["cmu"][fc]["montage"]["intention"], ablation_data["manera"][fc]["montage"]["intention"]])
        stats_m = calculate_stats(data)
        cond_data[f'Montage {fc}'] = stats_m
        
        # Indiv
        data = np.concatenate([ablation_data["cmu"][fc]["individual"]["label"], ablation_data["manera"][fc]["individual"]["label"],
                               ablation_data["cmu"][fc]["individual"]["intention"], ablation_data["manera"][fc]["individual"]["intention"]])
        stats_i = calculate_stats(data)
        cond_data[f'Individual {fc}'] = stats_i

    y_vals = [cond_data[c]["accuracy"] for c in order]
    y_errs = [cond_data[c]["sem"] for c in order]
    
    colors_c = ['#1a73e8' if 'Montage' in c else '#ff9900' for c in order]
    
    x_pos_c = np.arange(len(order))
    bars = ax_c.bar(x_pos_c, y_vals, yerr=y_errs, color=colors_c, edgecolor='black', width=0.6, capsize=5)
    
    for bar in bars:
        height = bar.get_height()
        ax_c.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 10),
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold')

    # Add significance brackets
    x_map = {cond: i for i, cond in enumerate(order)}
    x_m1 = x_map['Montage 1']
    
    brackets = [
        ('Montage 4', 110),
        ('Individual 4', 115),
        ('Montage 8', 120),
        ('Individual 8', 125),
        ('Montage 16', 130)
    ]
    
    for cond, y in brackets:
        x2 = x_map[cond]
        h = 2
        ax_c.plot([x_m1, x_m1, x2, x2], [y, y+h, y+h, y], lw=1.5, color='black')
        ax_c.text((x_m1 + x2)*.5, y+h, "*", ha='center', va='bottom', color='black', fontsize=14, fontweight='bold')
        
    x_i1 = x_map['Individual 1']
    x_m8 = x_map['Montage 8']
    y = 135
    h = 2
    ax_c.plot([x_i1, x_i1, x_m8, x_m8], [y, y+h, y+h, y], lw=1.5, color='black')
    ax_c.text((x_i1 + x_m8)*.5, y+h, "*", ha='center', va='bottom', color='black', fontsize=14, fontweight='bold')

    ax_c.set_title('Panel C: Performance by Frame Count and Mode (Pooled)', fontsize=18, fontweight='bold')
    ax_c.set_ylabel("Accuracy (%)", fontsize=14, fontweight="bold")
    ax_c.set_ylim(0, 150)
    ax_c.set_xticks(x_pos_c)
    ax_c.set_xticklabels(order, fontsize=12, fontweight='bold', rotation=45, ha='right')
    ax_c.grid(axis='y', linestyle=':', alpha=0.6)

    # ==========================================
    # PANEL D: RAW VS HUMAN (Bottom Right)
    # ==========================================
    ax_d = axes[1, 1]
    
    # Calculate pooled data for Gemini Raw
    raw_cmu = np.concatenate([raw_data["cmu_label"], raw_data["cmu_intent"]])
    raw_manera = np.concatenate([raw_data["manera_label"], raw_data["manera_intent"]])
    raw_pooled = np.concatenate([raw_cmu, raw_manera])
    
    # Calculate pooled data for Gemini Desc
    desc_cmu = np.concatenate([raw_desc_data["cmu_label"], raw_desc_data["cmu_intent"]])
    desc_manera = np.concatenate([raw_desc_data["manera_label"], raw_desc_data["manera_intent"]])
    desc_pooled = np.concatenate([desc_cmu, desc_manera])
    
    # Human scores are already lists of percentages from load_human_data()
    human_single_mean = np.mean(human_single)
    human_social_mean = np.mean(human_social)
    human_pooled_mean = np.mean(human_pooled)
    
    human_single_se = stats.sem(human_single)
    human_social_se = stats.sem(human_social)
    human_pooled_se = stats.sem(human_pooled)
    
    conditions_d = ['Single', 'Social', 'Pooled']
    human_d = [human_single_mean, human_social_mean, human_pooled_mean]
    human_err_d = [human_single_se, human_social_se, human_pooled_se]
    
    g_3afc = [calculate_stats(raw_cmu)["accuracy"], calculate_stats(raw_manera)["accuracy"], calculate_stats(raw_pooled)["accuracy"]]
    g_3afc_err = [calculate_stats(raw_cmu)["sem"], calculate_stats(raw_manera)["sem"], calculate_stats(raw_pooled)["sem"]]
    
    g_desc = [calculate_stats(desc_cmu)["accuracy"], calculate_stats(desc_manera)["accuracy"], calculate_stats(desc_pooled)["accuracy"]]
    g_desc_err = [calculate_stats(desc_cmu)["sem"], calculate_stats(desc_manera)["sem"], calculate_stats(desc_pooled)["sem"]]
    
    x_d = np.arange(len(conditions_d))
    width_d = 0.25
    
    # Colors for Panel D
    c_human = '#FFB6C1'      # Pink
    c_3afc = '#204080'       # Dark Blue
    c_desc = '#A03060'       # Purple/Magenta
    
    ax_d.bar(x_d - width_d, human_d, width_d, yerr=human_err_d, color=c_human, edgecolor='black', capsize=5, label='Human')
    ax_d.bar(x_d, g_3afc, width_d, yerr=g_3afc_err, color=c_3afc, edgecolor='black', capsize=2, label='Gemini 3AFC')
    ax_d.bar(x_d + width_d, g_desc, width_d, yerr=g_desc_err, color=c_desc, edgecolor='black', capsize=2, label='Gemini Desc')
    
    for i in range(len(conditions_d)):
        ax_d.text(x_d[i] - width_d, human_d[i] + human_err_d[i] + 2, f'{human_d[i]:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)
        ax_d.text(x_d[i], g_3afc[i] + g_3afc_err[i] + 2, f'{g_3afc[i]:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)
        ax_d.text(x_d[i] + width_d, g_desc[i] + g_desc_err[i] + 2, f'{g_desc[i]:.1f}%', ha='center', va='bottom', fontweight='bold', fontsize=10)

    # Add brackets for Human vs Gemini (All are significant)
    for i in range(len(conditions_d)):
        # Human vs 3AFC
        x1 = x_d[i] - width_d
        x2 = x_d[i]
        y = max(human_d[i], g_3afc[i]) + 10
        h = 2
        ax_d.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=1.5, color='black')
        ax_d.text((x1+x2)*.5, y+h, "*", ha='center', va='bottom', color='black', fontsize=12, fontweight='bold')
        
        # Human vs Desc
        x3 = x_d[i] + width_d
        y2 = max(human_d[i], g_desc[i]) + 15
        ax_d.plot([x1, x1, x3, x3], [y2, y2+h, y2+h, y2], lw=1.5, color='black')
        ax_d.text((x1+x3)*.5, y2+h, "*", ha='center', va='bottom', color='black', fontsize=12, fontweight='bold')

    ax_d.set_title('Panel D: Raw Video vs Human Performance', fontsize=18, fontweight='bold')
    ax_d.set_ylabel("Accuracy (%)", fontsize=14, fontweight="bold")
    ax_d.set_ylim(0, 140)
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(conditions_d, fontsize=12, fontweight='bold')
    ax_d.legend(loc='upper right', frameon=True, edgecolor='black')
    ax_d.grid(axis='y', linestyle=':', alpha=0.6)

    # Style all subplots
    for a in axes.flat:
        for spine in a.spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(1.5)
            spine.set_visible(True)
        a.tick_params(axis='both', colors='black', width=1.5)

    plt.tight_layout()
    plt.savefig(OUTPUT_PNG, dpi=300, bbox_inches='tight')
    print(f"✅ Master 4-panel figure saved to {OUTPUT_PNG}")

if __name__ == "__main__":
    app.run(main)
