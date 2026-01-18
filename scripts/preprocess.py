from pathlib import Path
import argparse
import csv

import numpy as np
import cv2
import openslide

PATCH_SIZE = 224


def get_objective_power(slide: openslide.OpenSlide):
    key = openslide.PROPERTY_NAME_OBJECTIVE_POWER
    val = slide.properties.get(key, None)
    if val is None:
        return None
    try:
        return float(val)
    except Exception:
        return None


def choose_target_level(slide: openslide.OpenSlide, target_mag=20.0):
    obj = get_objective_power(slide)
    if obj is None:
        return 0
    downs = list(slide.level_downsamples)
    mags = [obj / d for d in downs]
    diffs = [abs(m - target_mag) for m in mags]
    return int(np.argmin(diffs))


def read_lowest_level_rgb(slide: openslide.OpenSlide):
    low_level = slide.level_count - 1
    w, h = slide.level_dimensions[low_level]
    img_rgba = np.array(slide.read_region((0, 0), low_level, (w, h)))
    img_rgb = img_rgba[:, :, :3]
    return img_rgb, low_level


def tissue_mask_otsu(img_rgb: np.ndarray):
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    sat_blur = cv2.GaussianBlur(sat, (5, 5), 0)
    _, mask = cv2.threshold(sat_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def extract_patches_one_slide(
    slide_path: Path,
    slide_out_dir: Path,
    max_patches: int,
    master_writer,
    target_mag: float,
    tissue_ratio_thr: float,
    stride: int,
):
    slide = openslide.OpenSlide(str(slide_path))

    target_level = choose_target_level(slide, target_mag=target_mag)
    ds_target = float(slide.level_downsamples[target_level])

    low_rgb, low_level = read_lowest_level_rgb(slide)
    ds_low = float(slide.level_downsamples[low_level])

    mask = tissue_mask_otsu(low_rgb)
    mask01 = (mask > 0).astype(np.uint8)

    patch_footprint_level0 = int(round(PATCH_SIZE * ds_target))
    win_low = max(1, int(round(patch_footprint_level0 / ds_low)))

    stride_level0 = int(round(stride * ds_target))
    step_low = max(1, int(round(stride_level0 / ds_low)))

    h_low, w_low = mask01.shape

    ensure_dir(slide_out_dir)
    per_slide_csv = slide_out_dir / f"{slide_path.stem}_patches.csv"

    saved = 0
    with open(per_slide_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["slide", "patch_idx", "x_level0", "y_level0", "level", "downsample", "tissue_ratio"])

        for y in range(0, h_low - win_low + 1, step_low):
            if saved >= max_patches:
                break
            for x in range(0, w_low - win_low + 1, step_low):
                if saved >= max_patches:
                    break

                window = mask01[y:y + win_low, x:x + win_low]
                tissue_ratio = float(window.mean())
                if tissue_ratio < tissue_ratio_thr:
                    continue

                x_level0 = int(round(x * ds_low))
                y_level0 = int(round(y * ds_low))

                patch_rgba = np.array(slide.read_region((x_level0, y_level0), target_level, (PATCH_SIZE, PATCH_SIZE)))
                patch_rgb = patch_rgba[:, :, :3]

                gray = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY)
                if gray.mean() > 240:
                    continue

                out_path = slide_out_dir / f"{slide_path.stem}_p{saved:04d}.png"
                cv2.imwrite(str(out_path), cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2BGR))

                writer.writerow([slide_path.name, saved, x_level0, y_level0, target_level, ds_target, tissue_ratio])

                # master row: store relative path: <slide_stem>/<file.png>
                rel_path = f"{slide_path.stem}/{out_path.name}"
                master_writer.writerow([slide_path.name, saved, rel_path, x_level0, y_level0, target_level, ds_target, tissue_ratio])

                saved += 1

    slide.close()
    return saved, target_level, low_level


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", type=str, default="data/raw", help="Directory containing SVS files")
    ap.add_argument("--out_dir", type=str, default="data/processed/patches", help="Root output folder")
    ap.add_argument("--max_patches_per_slide", type=int, default=200)
    ap.add_argument("--max_slides", type=int, default=0, help="0 = process all slides")
    ap.add_argument("--target_mag", type=float, default=20.0)
    ap.add_argument("--tissue_ratio", type=float, default=0.5, help="Min tissue ratio (0..1)")
    ap.add_argument("--stride", type=int, default=224, help="Stride at target level (pixels)")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    svs_files = sorted(raw_dir.rglob("*.svs"))
    if not svs_files:
        print(f"No .svs files found under: {raw_dir}")
        return

    if args.max_slides and args.max_slides > 0:
        svs_files = svs_files[: args.max_slides]

    ensure_dir(out_dir)
    master_csv = out_dir / "patches_master.csv"

    print(f"Found {len(svs_files)} SVS files.")
    print(f"Processing {len(svs_files)} slide(s)...")
    print(f"Saving to: {out_dir.resolve()}")

    total_saved = 0
    with open(master_csv, "w", newline="") as mf:
        master_writer = csv.writer(mf)
        master_writer.writerow(["slide", "patch_idx", "patch_path", "x_level0", "y_level0", "level", "downsample", "tissue_ratio"])

        for slide_path in svs_files:
            slide_out = out_dir / slide_path.stem
            saved, target_level, low_level = extract_patches_one_slide(
                slide_path=slide_path,
                slide_out_dir=slide_out,
                max_patches=args.max_patches_per_slide,
                master_writer=master_writer,
                target_mag=args.target_mag,
                tissue_ratio_thr=args.tissue_ratio,
                stride=args.stride,
            )
            total_saved += saved
            print(f"Slide: {slide_path.name} | mask=L{low_level} | target=L{target_level} | saved={saved}")

    print(f"Done. Total patches saved: {total_saved}")
    print(f"Master CSV: {master_csv.resolve()}")


if __name__ == "__main__":
    main()