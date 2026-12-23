# Colorify

Grayscale-to-color image translation.

Last year: Kaggle notebooks for U-Net, ResNet-34, and Pix2Pix.

This upgrade keeps those notebooks and adds a runnable Lab pipeline: a COCO-trained U-Net that classifies ab color bins, plus the Zhang 2016 colorizer at runtime.

Notebook scores and the new measured runs are different. They are not mixed.

## Notebook results

Saved Kaggle outputs:

| Model | Saved metric |
|---|---|
| U-Net, 30 epochs | Average loss 0.1627. PSNR 8.31 dB. LPIPS 0.8116. CIEDE2000 23.4407 |
| ResNet-34, 30 epochs | Average loss 0.1629. PSNR 8.34 dB. LPIPS 0.8517. CIEDE2000 23.3363 |
| Pix2Pix, 20 epochs | Final G loss 99.9179, D loss 0.0283. PSNR 6.80 dB. LPIPS 0.8926. SSIM 0.1520 |

Those notebook PSNR values used a [0,1] formula on tensors normalized to [-1,1]. They are not comparable to the CLI PSNR below.

## Measured eval

PSNR uses range 255. Gray-copy can win PSNR because it keeps luminance exact. SSIM and the photo itself are the better check for a colorizer.

Public photos, n=4:

| Method | PSNR | SSIM |
|---|---|---|
| Gray-copy | 15.6107 | 0.7396 |
| Lab U-Net, ab bins | 15.4388 | 0.7290 |
| Zhang 2016 DNN | 21.7984 | 0.9352 |

COCO val holdout, n=200, after 1,600 train images:

| Method | PSNR | SSIM |
|---|---|---|
| Gray-copy | 25.9680 | 0.9445 |
| Lab U-Net, ab bins | 21.4635 | 0.9280 |
| Zhang 2016 DNN | 22.4934 | 0.9327 |

Zhang is the colorizer to run. The trained U-Net still under-colors many photos. Gray-copy stays the luminance floor.

## What it does

1. Keep the original training notebooks.
2. Train a Lab U-Net on a COCO subset. The head classifies 16x16 ab bins, with rare-color weights.
3. Colorize with the U-Net or with Zhang 2016 through OpenCV.
4. Score gray-copy, U-Net, and Zhang with PSNR and SSIM.

## Run

```powershell
git clone https://github.com/saadamir1/colorify.git
cd colorify
pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m colorify.cli seed
python -m colorify.cli train --epochs 12 --train-n 1600
python -m colorify.cli eval --coco-n 200
python -m colorify.cli colorize data/public/gray/oranges.jpg --method zhang
pytest -q
```

Zhang weights download on first use into `models/zhang/` and are not stored in git. OpenCV 4.x is required for the Caffe colorizer. OpenCV 5 removed that importer.

U-Net weights: `models/lab_unet.pt`.

Kaggle path used in the notebooks: `/kaggle/input/genai-colorify-dataset-version-1/`. For a local notebook run, point the dataloader at your own `gray/` and `color/` folders.

## Limits

- The trained U-Net is weaker than Zhang on these photos.
- Gray-copy can beat both models on PSNR.
- COCO images and Zhang caffemodel are not bundled.
- No hosted demo.
- Public eval photos: [`data/public/SOURCES.md`](data/public/SOURCES.md).

## License

MIT.
