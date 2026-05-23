import cv2
import numpy as np
import os
from PIL import Image, ImageEnhance
import random

INPUT_DIR = "F:\course_26-1\Course_neuro_web\data\original"
OUTPUT_DIR = "F:\course_26-1\Course_neuro_web\data\manipulated"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def random_rect(img):
    h, w = img.shape[:2]
    x1 = random.randint(0, w // 2)
    y1 = random.randint(0, h // 2)
    x2 = random.randint(x1 + 20, w)
    y2 = random.randint(y1 + 20, h)
    return x1, y1, x2, y2

def save(img, name, suffix):
    cv2.imwrite(os.path.join(OUTPUT_DIR, f"{name}_{suffix}.jpg"), img)

def gaussian_blur(img):
    return cv2.GaussianBlur(img, (15, 15), 0)

def local_blur(img):
    x1, y1, x2, y2 = random_rect(img)
    out = img.copy()
    out[y1:y2, x1:x2] = cv2.GaussianBlur(out[y1:y2, x1:x2], (25, 25), 0)
    return out

def add_noise(img):
    noise = np.random.normal(0, 25, img.shape).astype(np.int16)
    noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return noisy

def jpeg_artifacts(img):
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), random.randint(5, 30)]
    _, enc = cv2.imencode(".jpg", img, encode_param)
    return cv2.imdecode(enc, 1)

def local_brightness(img):
    x1, y1, x2, y2 = random_rect(img)
    pil = Image.fromarray(img)
    enhancer = ImageEnhance.Brightness(pil)
    bright = enhancer.enhance(random.uniform(1.5, 2.5))
    bright = np.array(bright)
    out = img.copy()
    out[y1:y2, x1:x2] = bright[y1:y2, x1:x2]
    return out

def local_contrast(img):
    x1, y1, x2, y2 = random_rect(img)
    pil = Image.fromarray(img)
    enhancer = ImageEnhance.Contrast(pil)
    cont = enhancer.enhance(random.uniform(1.5, 2.5))
    cont = np.array(cont)
    out = img.copy()
    out[y1:y2, x1:x2] = cont[y1:y2, x1:x2]
    return out

def warp_stretch(img):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = random_rect(img)
    patch = img[y1:y2, x1:x2]
    patch = cv2.resize(patch, (patch.shape[1], patch.shape[0] + random.randint(20, 60)))
    out = img.copy()
    out[y1:y1+patch.shape[0], x1:x1+patch.shape[1]] = patch
    return out

def warp_shrink(img):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = random_rect(img)
    patch = img[y1:y2, x1:x2]
    patch = cv2.resize(patch, (patch.shape[1], max(5, patch.shape[0] - random.randint(20, 60))))
    out = img.copy()
    out[y1:y1+patch.shape[0], x1:x1+patch.shape[1]] = patch
    return out

def rotate_patch(img):
    x1, y1, x2, y2 = random_rect(img)
    patch = img[y1:y2, x1:x2]
    center = (patch.shape[1]//2, patch.shape[0]//2)
    M = cv2.getRotationMatrix2D(center, random.randint(-45, 45), 1.0)
    rot = cv2.warpAffine(patch, M, (patch.shape[1], patch.shape[0]))
    out = img.copy()
    out[y1:y2, x1:x2] = rot
    return out

def clone_stamp(img):
    x1, y1, x2, y2 = random_rect(img)
    h, w = img.shape[:2]
    sx = random.randint(0, w - (x2 - x1))
    sy = random.randint(0, h - (y2 - y1))
    patch = img[sy:sy+(y2-y1), sx:sx+(x2-x1)]
    out = img.copy()
    out[y1:y2, x1:x2] = patch
    return out

def random_patch_insert(img):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = random_rect(img)
    patch = np.random.randint(0, 255, (y2-y1, x2-x1, 3), dtype=np.uint8)
    out = img.copy()
    out[y1:y2, x1:x2] = patch
    return out

def sharpen(img):
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])
    return cv2.filter2D(img, -1, kernel)

manipulations = [
    ("gaussian", gaussian_blur),
    ("local_blur", local_blur),
    ("noise", add_noise),
    ("jpeg", jpeg_artifacts),
    ("bright", local_brightness),
    ("contrast", local_contrast),
    ("stretch", warp_stretch),
    ("shrink", warp_shrink),
    ("rotate", rotate_patch),
    ("clone", clone_stamp),
    ("patch", random_patch_insert),
    ("sharpen", sharpen),
]

for filename in os.listdir(INPUT_DIR):
    if not filename.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    path = os.path.join(INPUT_DIR, filename)
    img = cv2.imread(path)
    name = os.path.splitext(filename)[0]

    for suffix, func in manipulations:
        try:
            out = func(img)
            save(out, name, suffix)
        except Exception as e:
            print(f"Ошибка в {suffix} для {filename}: {e}")