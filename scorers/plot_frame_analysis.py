import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

CSV_PATH = "/google/src/cloud/akadambi/pld/google3/experimental/users/akadambi/pld_project/summary_accuracy.csv"

def load_and_pool_data():
    if not os.path.exists(CSV_PATH):
        print(f"File not found: {CSV_PATH}")
        return None
        
    df = pd.read_csv(CSV_PATH)
    df['N_Correct'] = (df['Accuracy (%)'] / 100 * df['N']).round().astype(int)
    grouped = df.groupby('Condition').agg({'N_Correct': 'sum', 'N': 'sum'}).reset_index()
    grouped['Accuracy'] = grouped['N_Correct'] / grouped['N'] * 100
    
    # Calculate Standard Error of Proportion
    p = grouped['Accuracy'] / 100
    grouped['SEM'] = np.sqrt(p * (1 - p) / grouped['N']) * 100
    
    return grouped

def main(argv):
    df = load_and_pool_data()
    if df is None: return
    
    order = [
        'Montage 1', 'Individual 1',
        'Montage 4', 'Individual 4',
        'Montage 8', 'Individual 8',
        'Montage 16', 'Individual 16'
    ]
    
    df = df[df['Condition'].isin(order)]
    df = df.set_index('Condition').loc[order].reset_index()
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    colors = ['#1a73e8' if 'Montage' in c else '#ff9900' for c in df['Condition']]
    
    # Plot bars with error bars
    bars = ax.bar(df['Condition'], df['Accuracy'], yerr=df['SEM'], color=colors, edgecolor='black', width=0.6, capsize=5)
    
    # Add values on bars - MOVED HIGHER (xytext=(0, 10))
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 10), # Increased offset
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
        ax.plot([x_m1, x_m1, x2, x2], [y, y+h, y+h, y], lw=1.5, color='black')
        ax.text((x_m1 + x2)*.5, y+h, "*", ha='center', va='bottom', color='black', fontsize=14, fontweight='bold')
        
    x_i1 = x_map['Individual 1']
    x_m8 = x_map['Montage 8']
    y = 135
    h = 2
    ax.plot([x_i1, x_i1, x_m8, x_m8], [y, y+h, y+h, y], lw=1.5, color='black')
    ax.text((x_i1 + x_m8)*.5, y+h, "*", ha='center', va='bottom', color='black', fontsize=14, fontweight='bold')

    ax.set_title('Gemini 3.1 Performance by Frame Count and Mode (Pooled)', fontsize=16, fontweight='bold', pad=20)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_ylim(0, 150)
    
    for spine in ax.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(1.5)
        spine.set_visible(True)
        
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    plt.xticks(rotation=45, ha='right', fontweight='bold')
    
    plt.tight_layout()
    plot_path = "/google/src/cloud/akadambi/pld/google3/experimental/users/akadambi/pld_project/frame_analysis_pooled.png"
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Saved plot to {plot_path}")
    plt.close()

if __name__ == "__main__":
    from absl import app
    app.run(main)
