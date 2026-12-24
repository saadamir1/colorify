# Terminal trace

## 22 Dec 2026

- Clone: `D:\MYAPPS\uni-portfolio\colorify`.
- README now quotes saved U-Net / ResNet / Pix2Pix metrics.
- Roll numbers removed from notebook headers.

## 23 Dec 2026

- Added `src/colorify` metrics CLI.
- Wikimedia 640px thumbs returned HTTP 400. Switched to 500px standard size.
- `python -m colorify.cli eval`: n=4, mean PSNR 15.6107, mean SSIM 0.7396.
- `pytest -q`: 3 passed.

## 23 Dec 2026 — train + Zhang

- COCO val subset: 2,000 images from HF `vikhyatk/coco-val` into `data/raw/coco_val`. Not committed.
- Zhang caffemodel downloaded to `models/zhang/` (128,946,764 bytes). Not committed.
- OpenCV 5.1 cannot load Caffe. Installed `opencv-python-headless` 4.14 in the uni venv.
- Regression U-Net collapsed toward gray. Retrained as 16x16 ab-bin classifier, 12 epochs, 1,600 images.
- `python -m colorify.cli eval --coco-n 200`: public Zhang PSNR/SSIM 21.7984 / 0.9352. U-Net 15.4388 / 0.7290. Gray-copy 15.6107 / 0.7396.
- COCO holdout n=200: gray 25.968 / 0.9445, U-Net 21.4635 / 0.9280, Zhang 22.4934 / 0.9327.
- `pytest -q`: 4 passed.

## 24 Dec 2026 — stronger train + demo

- COCO train subset: 8,000 filtered images from HF `ayushshah/coco-2017-image-colorization-224` into `D:\temp\coco\train_color_224`. Not committed.
- Train: ResNet-18 U-Net, 16 epochs, batch 8, size 160, CUDA. CE 4.3764 → 2.8373.
- Weights: `models/lab_unet.pt` 57,427,795 bytes.
- `python -m colorify.cli eval --coco-n 200`: public U-Net PSNR/SSIM 18.4955 / 0.8395. Zhang 21.7984 / 0.9352. Gray-copy 15.6107 / 0.7396.
- COCO holdout n=200: gray 25.968 / 0.9445, U-Net 20.4816 / 0.9085, Zhang 22.4934 / 0.9327.
- Flask demo: `python app.py` on port 5001.
- `pytest -q`: 6 passed.

## 24 Dec 2026 — compare UI

- Result page: gray | U-Net | Zhang. Temperature slider. Download.
- `colorize_unet` now accepts temperature.
- No retrain. Scores unchanged.
- `pytest -q`: 8 passed.

## 24 Dec 2026 — photo lab UI

- Restyled `templates/index.html` and `templates/result.html` as a warm photo lab.
- Flask `debug=False`, so restart port 5001 after the template change.
