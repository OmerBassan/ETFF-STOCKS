import json
import uuid

file_path = r'c:\Users\Omer Bassan\Desktop\Projects\Generative ETF Forecaster\notebooks\train_colab.ipynb'

with open(file_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Update cell 1 (Markdown)
new_source = [
    "# ETF Forecaster \u2014 V1.2 Sparse ALiBi & Dual-Channel Spatial\n",
    "\n",
    "**Architecture:** Asset Embed (2->16) + DNA (16) \u2192 32-dim Local \u2192 Temporal Sparse ALiBi (180-day) \u2192 Dual-Channel Spatial Attn \u2192 Context Agg (160-dim) \u2192 3-Expert MoE \u00b7 Vector Trend Loss \u00b7 Walk-Forward Validation\n",
    "\n",
    "**Features:**\n",
    "- \u2705 **180-Day Sparse Temporal:** O(L log L) active query identification via Top-K sampling\n",
    "- \u2705 **Dual-Channel Spatial:** Magnitude/Inverse correlation mapping alongside uniform direction logic\n",
    "- \u2705 **Multivariate Support:** Price and Volume channels processed in parallel\n",
    "- \u2705 Full Google Drive integration & Auto-Recovery\n",
    "- \u2705 Drive-based caching (Auto-detects and upgrades V1.0 cache)\n"
]

nb['cells'][0]['source'] = new_source

with open(file_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Updated train_colab.ipynb successfully!")
