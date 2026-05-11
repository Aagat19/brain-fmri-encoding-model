import matplotlib.pyplot as plt
import numpy as np
import os

os.makedirs('outputs', exist_ok=True)

# 1. Model comparison plot
models = ['AlexNet + Ridge\n(Baseline)', 'DINOv2 + MLP', 'DINOv2 + Ridge\n(Ours)']
scores = [0.1411, 0.1352, 0.1550]
colors = ['#cccccc', '#88bbbb', '#ee8866']

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(models, scores, color=colors, edgecolor='black', linewidth=1.2)
ax.set_ylabel('Mean Combined Score (raw $R^2$)', fontsize=11)
ax.set_title('Model Performance Comparison', fontsize=12, fontweight='bold')
ax.set_ylim(0, 0.20)
ax.grid(axis='y', linestyle='--', alpha=0.7)

for bar in bars:
    yval = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, yval + 0.003, f'{yval:.4f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('outputs/model_comparison.png', dpi=300)
plt.close()

# 2. Per-subject scores for DINOv2 + Ridge
subjects = [f'Subj {i}' for i in range(1, 9)]
lh_scores = [0.1648, 0.1836, 0.1383, 0.1205, 0.2488, 0.1245, 0.1285, 0.0944]
rh_scores = [0.1708, 0.1775, 0.1443, 0.1528, 0.2419, 0.1503, 0.1370, 0.1026]
comb_scores = [0.1678, 0.1805, 0.1413, 0.1367, 0.2454, 0.1374, 0.1327, 0.0985]

x = np.arange(len(subjects))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(x - width, lh_scores, width, label='Left Hemisphere', color='#4c72b0')
ax.bar(x, rh_scores, width, label='Right Hemisphere', color='#dd8452')
ax.bar(x + width, comb_scores, width, label='Combined', color='#55a868')

ax.set_ylabel('Score (raw $R^2$)', fontsize=11)
ax.set_title('DINOv2 + Ridge: Per-Subject Performance', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(subjects)
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig('outputs/per_subject_scores_ridge.png', dpi=300)
plt.close()

print("Figures generated successfully in outputs/")
