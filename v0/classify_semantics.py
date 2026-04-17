"""
Classify images from each degradation dataset into semantic categories.
Uses ResNet50 + keyword-based ImageNet→semantic category mapping.
"""

import os, sys, random, json
import torch
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
from collections import defaultdict

PROJECT_ROOT = '/data/CA001/CFRec/OODImage'
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

# Load category mapping
with open('DGCFR/imagenet_category_mapping.json') as f:
    raw = json.load(f)
# Convert to sets for fast lookup
CAT_INDICES = {cat: set(info['indices']) for cat, info in raw.items()}
CATEGORIES = list(CAT_INDICES.keys())

def class_to_category(pred_class):
    """Map ImageNet class index to semantic category (priority: Animal > Crowd > Furniture > Building)."""
    if pred_class in CAT_INDICES['Animal']:
        return 'Animal'
    elif pred_class in CAT_INDICES['Crowd']:
        return 'Crowd'
    elif pred_class in CAT_INDICES['Furniture']:
        return 'Furniture'
    elif pred_class in CAT_INDICES['Building']:
        return 'Building'
    else:
        return 'Other'

# Load ResNet50
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
model = model.to(device).eval()

preprocess = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

SAMPLE_PER_DATASET = 300

# Degradation datasets (use clean/GT images to avoid degradation bias)
datasets = {
    'Denoise':   'data/Train/Denoise/',
    'Derain':    'data/Train/Derain/gt/',
    'Dehaze':    'data/Train/Dehaze/original/',
    'Deblur':    'data/Train/Deblur/sharp/',
    'Lowlight':  'data/Train/lowlight/high/',
}

results = {}
all_category_data = defaultdict(lambda: defaultdict(int))

for de_name, dir_path in datasets.items():
    files = [f for f in os.listdir(dir_path)
             if f.lower().endswith(('.png','.jpg','.jpeg','.bmp'))]
    n_sample = min(SAMPLE_PER_DATASET, len(files))
    sampled = random.Random(42).sample(files, n_sample)
    print(f'{de_name}: sampling {n_sample}/{len(files)} files...')

    cat_counts = defaultdict(int)
    batch_imgs = []

    for fname in sampled:
        try:
            img = Image.open(os.path.join(dir_path, fname)).convert('RGB')
            batch_imgs.append(preprocess(img))
        except Exception as e:
            continue

        if len(batch_imgs) == 32:
            with torch.no_grad():
                batch = torch.stack(batch_imgs).to(device)
                preds = model(batch).argmax(dim=1).cpu().numpy()
            for pred in preds:
                cat = class_to_category(int(pred))
                cat_counts[cat] += 1
                all_category_data[de_name][cat] += 1
            batch_imgs = []

    if batch_imgs:
        with torch.no_grad():
            batch = torch.stack(batch_imgs).to(device)
            preds = model(batch).argmax(dim=1).cpu().numpy()
        for pred in preds:
            cat = class_to_category(int(pred))
            cat_counts[cat] += 1
            all_category_data[de_name][cat] += 1

    total = sum(cat_counts.values())
    pct = {k: round(v/total*100, 1) for k, v in cat_counts.items()}
    results[de_name] = {'counts': dict(cat_counts), 'percentages': pct, 'total': total}
    print(f'  -> {dict(cat_counts)}  ({pct})')

# Overall statistics
print('\n=== Overall ===')
all_counts = defaultdict(int)
for de_name, cats in all_category_data.items():
    for cat, cnt in cats.items():
        all_counts[cat] += cnt
total_all = sum(all_counts.values())
pct_all = {k: round(v/total_all*100, 1) for k, v in all_counts.items()}
print(f'Total classified: {total_all} | {dict(pct_all)}')

# Save results
with open('DGCFR/semantic_classification_results.json', 'w') as f:
    json.dump({'per_dataset': results, 'overall': dict(pct_all)}, f, indent=2)
print('Saved: DGCFR/semantic_classification_results.json')
print(json.dumps(results, indent=2))
