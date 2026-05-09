import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = ROOT
MODEL_PATH = WEB_ROOT / 'assets' / 'model' / 'save_model_fusar_selfmodify.onnx'
MANIFEST_PATH = WEB_ROOT / 'assets' / 'samples-manifest.js'
GENERATED_DIR = WEB_ROOT / 'assets' / 'samples-generated'

IMAGE_SIZE = 112
RESIZE_SIZE = 128
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

FUSAR_CLASSES = [
    'Bridges',
    'Cargo',
    'CoastalLands_island',
    'Fishing',
    'LandPatches',
    'OtherShip',
    'SeaClutterWaves',
    'SeaPatches',
    'StrongFalseAlarms',
    'Tanker',
]

FUSAR_SAMPLES = [
    ('Bridges', 'assets/samples/bridges.png'),
    ('Cargo', 'assets/samples/cargo.jpg'),
    ('CoastalLands_island', 'assets/samples/coastal-island.png'),
    ('Fishing', 'assets/samples/fishing.jpg'),
    ('LandPatches', 'assets/samples/land-patches.png'),
    ('OtherShip', 'assets/samples/other-ship.jpg'),
    ('SeaClutterWaves', 'assets/samples/sea-clutter-waves.png'),
    ('SeaPatches', 'assets/samples/sea-patches.png'),
    ('StrongFalseAlarms', 'assets/samples/strong-false-alarms.png'),
    ('Tanker', 'assets/samples/tanker.jpg'),
]

DATASETS = {
    'fusar': {
        'title': 'FUSAR',
        'subtitle': '10 类样例',
        'classes': FUSAR_CLASSES,
        'samples': FUSAR_SAMPLES,
    },
    'mstar': {
        'title': 'MSTAR',
        'subtitle': '10 类样例',
        'path': Path(r'E:\浏览器下载\文件\kan系列\few_shot_classification\finetune\data\MSTAR_SOC\TEST'),
    },
    'saracd': {
        'title': 'SAR-ACD',
        'subtitle': '6 类样例',
        'path': Path(r'E:\浏览器下载\文件\kan系列\few_shot_classification\finetune\data\SAR-ACD-main\SARACD\val'),
    },
}


def load_session() -> ort.InferenceSession:
    return ort.InferenceSession(str(MODEL_PATH), providers=['CPUExecutionProvider'])


def preprocess_image(image_path: Path) -> np.ndarray:
    image = Image.open(image_path).convert('RGB')
    width, height = image.size
    scale = max(RESIZE_SIZE / width, RESIZE_SIZE / height)
    draw_width = int(round(width * scale))
    draw_height = int(round(height * scale))
    resized = image.resize((draw_width, draw_height), Image.BILINEAR)

    canvas = Image.new('RGB', (RESIZE_SIZE, RESIZE_SIZE), (255, 255, 255))
    offset_x = (RESIZE_SIZE - draw_width) // 2
    offset_y = (RESIZE_SIZE - draw_height) // 2
    canvas.paste(resized, (offset_x, offset_y))

    cropped = canvas.crop((8, 8, 8 + IMAGE_SIZE, 8 + IMAGE_SIZE))
    data = np.asarray(cropped, dtype=np.float32) / 255.0
    data = (data - MEAN) / STD
    chw = np.transpose(data, (2, 0, 1))[None, ...]
    return chw.astype(np.float32, copy=False)


def iter_dataset_files(dataset_root: Path):
    class_names = [item.name for item in sorted(dataset_root.iterdir()) if item.is_dir()]
    for class_name in class_names:
        class_dir = dataset_root / class_name
        files = []
        for file_path in sorted(class_dir.rglob('*')):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tif', '.tiff'}:
                continue
            files.append(file_path)
        yield class_name, files


def infer_dataset(session: ort.InferenceSession, dataset_root: Path):
    input_name = session.get_inputs()[0].name
    class_names = []
    confusion = None
    predictions_by_class = defaultdict(list)
    output_count = session.get_outputs()[0].shape[-1]
    confusion = np.zeros((len([d for d in dataset_root.iterdir() if d.is_dir()]), output_count), dtype=np.int32)

    for class_index, (class_name, files) in enumerate(iter_dataset_files(dataset_root)):
        class_names.append(class_name)
        for image_path in files:
            tensor = preprocess_image(image_path)
            outputs = session.run(None, {input_name: tensor})[0][0]
            output_index = int(np.argmax(outputs))
            confusion[class_index, output_index] += 1
            predictions_by_class[class_name].append({
                'path': image_path,
                'output_index': output_index,
                'score': float(outputs[output_index]),
            })

    return class_names, confusion, predictions_by_class


def best_assignment(confusion: np.ndarray):
    rows, cols = confusion.shape
    scores = [[int(confusion[row, col]) for col in range(cols)] for row in range(rows)]
    memo = {}

    def dp(row_index: int, used_mask: int):
        key = (row_index, used_mask)
        if key in memo:
            return memo[key]
        if row_index == rows:
            return 0, []

        best_score = -1
        best_path = []
        for col in range(cols):
            if used_mask & (1 << col):
                continue
            tail_score, tail_path = dp(row_index + 1, used_mask | (1 << col))
            total_score = scores[row_index][col] + tail_score
            if total_score > best_score:
                best_score = total_score
                best_path = [col] + tail_path
        memo[key] = (best_score, best_path)
        return memo[key]

    return dp(0, 0)


def best_per_class_mapping(confusion: np.ndarray):
    mapping = []
    for row_index in range(confusion.shape[0]):
        mapping.append(int(np.argmax(confusion[row_index])))
    return mapping


def copy_selected_sample(dataset_key: str, class_name: str, image_path: Path) -> str:
    target_dir = GENERATED_DIR / dataset_key
    target_dir.mkdir(parents=True, exist_ok=True)
    target_name = f"{class_name}{image_path.suffix.lower()}"
    target_path = target_dir / target_name
    shutil.copy2(image_path, target_path)
    relative = target_path.relative_to(WEB_ROOT).as_posix()
    return relative


def build_dataset_entry(session: ort.InferenceSession, dataset_key: str, config: dict):
    if dataset_key == 'fusar':
        return {
            'key': dataset_key,
            'title': config['title'],
            'subtitle': config['subtitle'],
            'labelMode': 'direct',
            'outputMap': [{'label': label, 'outputIndex': index} for index, label in enumerate(config['classes'])],
            'samples': [
                {
                    'label': label,
                    'file': file_path,
                    'source': f'{config["title"]} · {label}',
                }
                for label, file_path in config['samples']
            ],
        }

    class_names, confusion, predictions_by_class = infer_dataset(session, config['path'])
    _, assignment = best_assignment(confusion)
    fallback_assignment = best_per_class_mapping(confusion)
    output_map = []
    samples = []

    for row_index, class_name in enumerate(class_names):
        mapped_output = assignment[row_index]
        candidates = [
            item for item in predictions_by_class[class_name]
            if item['output_index'] == mapped_output
        ]
        if not candidates:
            mapped_output = fallback_assignment[row_index]
        output_map.append({'label': class_name, 'outputIndex': mapped_output})
        candidates = [
            item for item in predictions_by_class[class_name]
            if item['output_index'] == mapped_output
        ]
        if not candidates:
            raise RuntimeError(f'{dataset_key} 的类别 {class_name} 没有找到匹配输出 {mapped_output} 的正确样例。')
        candidates.sort(key=lambda item: item['score'], reverse=True)
        chosen = candidates[0]
        relative_file = copy_selected_sample(dataset_key, class_name, chosen['path'])
        samples.append({
            'label': class_name,
            'file': relative_file,
            'source': f'{config["title"]} · {class_name}',
            'mappedOutputIndex': mapped_output,
        })

    return {
        'key': dataset_key,
        'title': config['title'],
        'subtitle': config['subtitle'],
        'labelMode': 'mapped',
        'outputMap': output_map,
        'samples': samples,
    }


def write_manifest(manifest: dict):
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    content = 'window.SAMPLE_MANIFEST = ' + json.dumps(manifest, ensure_ascii=False, indent=2) + ';\n'
    MANIFEST_PATH.write_text(content, encoding='utf-8')


def main():
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    session = load_session()
    manifest = {'datasets': []}

    for dataset_key, config in DATASETS.items():
        entry = build_dataset_entry(session, dataset_key, config)
        manifest['datasets'].append(entry)

    write_manifest(manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()