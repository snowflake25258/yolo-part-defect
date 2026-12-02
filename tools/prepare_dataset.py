# -*- coding: utf-8 -*-
"""把原始数据集压缩成可直接训练的 YOLO 数据集。

原始数据是现场相机出的 1280×1024 BMP（单张 3.9 MB），整体 3.4 GB，没法进仓库。
但训练时 imgsz=640，图片本来就会被缩到 640 长边——所以按 640 长边存 JPEG，
模型实际用到的像素一点没少，体积降到 1/60 左右。

用法：
    python tools/prepare_dataset.py --src D:\\raw\\part-defect --dst data/part-defect \\
        --names "Pass,Outer broken,Fixed plate broken" --long-side 640 --quality 85

    # 只要一部分（比如只提交一个能跑的小样本）
    python tools/prepare_dataset.py --src ... --dst ... --limit 200
"""
import argparse
import glob
import os
import shutil
import sys

from PIL import Image

SPLITS = ("train", "val", "test")


def convert_one(src_img, dst_img, long_side, quality):
    with Image.open(src_img) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = long_side / max(w, h)
        if scale < 1:
            im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
        im.save(dst_img, "JPEG", quality=quality, optimize=True, progressive=True)


def main():
    ap = argparse.ArgumentParser(description="压缩原始图片数据集为 YOLO 可训练格式")
    ap.add_argument("--src", required=True, help="原始数据集根目录（含 images/{train,val,test} 与 labels/{...}）")
    ap.add_argument("--dst", required=True, help="输出目录，例如 data/part-defect")
    ap.add_argument("--names", required=True, help="类别名，逗号分隔，顺序与 labels 里的 class id 一致")
    ap.add_argument("--long-side", type=int, default=640, help="长边像素，默认 640（= 训练 imgsz）")
    ap.add_argument("--quality", type=int, default=85, help="JPEG 质量，默认 85")
    ap.add_argument("--limit", type=int, default=0, help="每个 split 最多转多少张，0 表示全部（用于做小样本）")
    ap.add_argument("--clean", action="store_true", help="转换前清空输出目录")
    args = ap.parse_args()

    if args.clean and os.path.isdir(args.dst):
        shutil.rmtree(args.dst)

    names = [n.strip() for n in args.names.split(",")]
    total_in = total_out = 0
    stats = {}

    for split in SPLITS:
        src_img_dir = os.path.join(args.src, "images", split)
        src_lab_dir = os.path.join(args.src, "labels", split)
        if not os.path.isdir(src_img_dir):
            continue
        dst_img_dir = os.path.join(args.dst, "images", split)
        dst_lab_dir = os.path.join(args.dst, "labels", split)
        os.makedirs(dst_img_dir, exist_ok=True)
        os.makedirs(dst_lab_dir, exist_ok=True)

        imgs = sorted(glob.glob(os.path.join(src_img_dir, "*")))
        imgs = [p for p in imgs if os.path.splitext(p)[1].lower() in (".bmp", ".png", ".jpg", ".jpeg")]
        if args.limit:
            imgs = imgs[: args.limit]

        n = 0
        for src in imgs:
            stem = os.path.splitext(os.path.basename(src))[0]
            dst = os.path.join(dst_img_dir, stem + ".jpg")
            try:
                convert_one(src, dst, args.long_side, args.quality)
            except Exception as e:  # 坏图跳过，不中断整批
                print(f"  ! 跳过 {src}: {e}")
                continue
            total_in += os.path.getsize(src)
            total_out += os.path.getsize(dst)
            n += 1

            lab = os.path.join(src_lab_dir, stem + ".txt")
            if os.path.exists(lab) and os.path.getsize(lab) > 0:
                shutil.copyfile(lab, os.path.join(dst_lab_dir, stem + ".txt"))
            else:
                # 负样本（无目标）也要保留一个空标签，否则 YOLO 会当成没有这张图
                open(os.path.join(dst_lab_dir, stem + ".txt"), "w").close()

        stats[split] = n
        print(f"  {split}: {n} 张")

    yaml_path = os.path.join(args.dst, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("# 由 tools/prepare_dataset.py 生成\n")
        f.write("# 路径相对本文件，直接用 `yolo detect train data=<本文件>` 即可\n")
        for split in SPLITS:
            if split in stats:
                f.write(f"{split}: images/{split}\n")
        f.write(f"\nnc: {len(names)}\nnames:\n")
        for i, n in enumerate(names):
            f.write(f"  {i}: {n}\n")

    mb_in = total_in / 1024**2
    mb_out = total_out / 1024**2
    print(f"\n完成：{sum(stats.values())} 张，{mb_in:.0f} MB -> {mb_out:.1f} MB"
          f"（压缩到 {mb_out / mb_in * 100:.1f}%）")
    print(f"数据集描述文件：{yaml_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
