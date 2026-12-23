import pandas as pd
import geopandas as gpd
import openslide
from openslide import OpenSlide
from pathlib import Path
import random
from tqdm import tqdm
from PIL import Image, ImageDraw
import numpy as np
import multiprocessing as mp
from functools import partial, reduce
import itertools
import re
import warnings
from collections import defaultdict

DATA_DIR = Path("/data/irb/pharmacometrics/pro00117942/")
DIGITIZED_SLIDES_DIR = DATA_DIR / "digitized_slides_INOVA"
ANNOTATIONS_DIR = DATA_DIR / "hover_next_predictions_INOVA"
PATCH_IMAGES_DIR = DATA_DIR / "trident_processed_INOVA" / "20x_512px_0px_overlap" / "patch_images"
OUT_DIR = DATA_DIR / "patches_for_review_INOVA"
RANDOM_STATE = 42
PATCH_X_DIM_AT_MAGNIFICATION = 512
PATCH_Y_DIM_AT_MAGNIFICATION = 512
MAGNIFICATION = 20

# prevents a decompression error when reading large patches. If still having an error, increase LARGE_ENOUGH_NUMBER
from PIL import PngImagePlugin
LARGE_ENOUGH_NUMBER = 100
PngImagePlugin.MAX_TEXT_CHUNK = LARGE_ENOUGH_NUMBER * (1024**2)

N_STUDY_IDS_TO_SELECT = 4
N_SLIDES_PER_STUDY_ID = 1
N_PATCHES_PER_SLIDE = 4
CENTROID_ANNOTATION_RADIUS = 6

CELL_TYPE_TO_COLOR_MAP = {"connective-tissue-cell" : "yellow", 
                          "eosinophil" : "yellow", 
                          "epithelial-cell" : "yellow", 
                          "lymphocyte" : "yellow", 
                          "mitosis" : "yellow", 
                          "neutrophil" : "yellow", 
                          "plasma-cell" : "yellow"}

CELL_OUTLINE_COLOR = "black"
CELL_OUTLINE_WIDTH = 2

assert DIGITIZED_SLIDES_DIR.exists()
assert ANNOTATIONS_DIR.exists()
assert PATCH_IMAGES_DIR.exists()
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

def select_random_patches(selected_slide : str, n_patches_per_slide : int) -> list[Path]:
    slide_dir_with_patches = PATCH_IMAGES_DIR / selected_slide
    patches = list(slide_dir_with_patches.glob("*.png"))
    assert len(patches) >= n_patches_per_slide, f"{slide_dir_with_patches} doesn't appear to have enough patches to select from. Requested {n_patches_per_slide} but only found {len(patches)}!"
    selected_patches = random.sample(patches, k=n_patches_per_slide)
    return selected_patches

def get_annotations_inside_patch(patch_img_path : Path, annotations_for_slide_dir : Path, scale_factors : (float, float)) -> pd.DataFrame:
    patch_information_pattern = re.compile(r'(\d{6})_x(\d+)_y(\d+)')
    match = re.match(patch_information_pattern, patch_img_path.stem)
    if match is None:
        raise ValueError(f"{patch_img_path} does not match pattern {patch_information_pattern}")
    patch_num = int(match.group(1))
    # NOTE: the coordinate convention here specifies the TOP LEFT of the box
    ymin = int(match.group(3))
    xmin = int(match.group(2))

    patch_x_dim_at_thumbnail = PATCH_X_DIM_AT_MAGNIFICATION * scale_factors[0]
    patch_y_dim_at_thumbnail = PATCH_Y_DIM_AT_MAGNIFICATION * scale_factors[1]
    xmax = xmin + patch_x_dim_at_thumbnail
    ymax = ymin + patch_y_dim_at_thumbnail
    
    annotations_df = pd.concat([pd.read_csv(tsv_file, sep="\t") for tsv_file in annotations_for_slide_dir.glob("*.tsv")])
    annotations_inside_patch = annotations_df[annotations_df["x"].between(xmin, xmax) & annotations_df["y"].between(ymin, ymax)]
    if len(annotations_inside_patch) == 0:
        warnings.warn(f"No cells found for patch {patch_img_path.stem}. Check to ensure this patch has tissue.")

    return annotations_inside_patch
    

def create_and_save_patches(selected_slide : Path) -> None:
    selected_patches = select_random_patches(selected_slide.stem, N_PATCHES_PER_SLIDE)
    for i, patch_img_path in enumerate(selected_patches):
        slide = OpenSlide(selected_slide)
        scale_factor_x = float(slide.properties[openslide.PROPERTY_NAME_OBJECTIVE_POWER]) / MAGNIFICATION
        scale_factor_y = float(slide.properties[openslide.PROPERTY_NAME_OBJECTIVE_POWER]) / MAGNIFICATION
        scale_factors = (scale_factor_x, scale_factor_y)

        img_size_at_thumbnail = (int(PATCH_X_DIM_AT_MAGNIFICATION * scale_factor_x), int(PATCH_Y_DIM_AT_MAGNIFICATION * scale_factor_y))
        patch_img = Image.open(patch_img_path).convert('RGB').resize(img_size_at_thumbnail)

        annotations_for_slide_dir = ANNOTATIONS_DIR / selected_slide.stem
        annotations_df = get_annotations_inside_patch(patch_img_path, annotations_for_slide_dir, scale_factors)
        outpath = OUT_DIR / selected_slide.stem / f"patch_{i}"
        outpath.mkdir(parents=True, exist_ok=True)
        patch_img.save(outpath / f"patch.jpg")

        for cell_type in annotations_df["name"].unique():
            cells = annotations_df[annotations_df["name"] == cell_type]
            img_copy = patch_img.copy()
            draw = ImageDraw.Draw(img_copy)
            for cell in cells.to_dict(orient="records"):
                patch_information_pattern = re.compile(r'(\d{6})_x(\d+)_y(\d+)')
                match = re.match(patch_information_pattern, patch_img_path.stem)
                if match is None:
                    raise ValueError()
                x_min = float(match.group(2))
                y_min = float(match.group(3))
                draw.circle((cell["x"] - x_min, cell["y"] - y_min), CENTROID_ANNOTATION_RADIUS, width=CELL_OUTLINE_WIDTH, outline="yellow")
            img_copy.save(outpath / f"{cell_type}.jpg")

if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    study_ids_to_slides_map = defaultdict(list)
    for slide_path in DIGITIZED_SLIDES_DIR.glob("*.svs"):
        pattern = re.compile(r'INCR(\d{4}).+')
        match = re.match(pattern, slide_path.stem)
        if match is None:
            raise ValueError()
        study_id = match.group(1)
        study_ids_to_slides_map[study_id].append(slide_path)
        
    selected_study_ids = random.sample(list(study_ids_to_slides_map.keys()), k=N_STUDY_IDS_TO_SELECT)
    selected_slides = [random.sample(study_ids_to_slides_map[id], k=N_SLIDES_PER_STUDY_ID) for id in selected_study_ids]
    selected_slides = list(itertools.chain.from_iterable(selected_slides))

    print(selected_slides)
    
    nproc = mp.cpu_count()
    print(f"Using {nproc} workers to create and save patches")
    with mp.Pool(mp.cpu_count()) as pool:
        _ = pool.map(create_and_save_patches, selected_slides)
