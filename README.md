# Colorify

Grayscale-to-color image translation.

Last year: Kaggle notebooks for U-Net, ResNet-34, and Pix2Pix.

This upgrade keeps those notebooks and adds a runnable Lab pipeline: an ImageNet ResNet-18 U-Net that classifies ab color bins, a local Flask demo, and the Zhang 2016 colorizer as a published baseline.

Notebook scores and the new measured runs are different. They are not mixed.

## Why this shape

A colorization repo is judged on photos, a baseline, and metrics that can fail. This keeps last year's U-Net idea, then trains a stronger Lab classifier on a filtered COCO subset.

Kept: Lab color space, ab-bin classification, rare-color weights, annealed-mean decode, pretrained ResNet encoder, Zhang 2016 as a baseline.

Set aside: ImageNet-scale training, Zhang fine-tune, GAN colorizers, and hosted demos. Those would be a new project, not a small upgrade of this one.

## Samples

Public photos. Left to right: gray input, trained U-Net, original color.

Eiffel:

![Eiffel gray](docs/samples/eiffel-gray.jpg)
![Eiffel U-Net](docs/samples/eiffel-unet.jpg)
![Eiffel original](docs/samples/eiffel-color.jpg)

Sunflower, where petals still under-color:

![Sunflower gray](docs/samples/sunflower-gray.jpg)
![Sunflower U-Net](docs/samples/sunflower-unet.jpg)
![Sunflower original](docs/samples/sunflower-color.jpg)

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
| ResNet-18 Lab U-Net | 18.4955 | 0.8395 |
| Zhang 2016 DNN | 21.7984 | 0.9352 |

COCO val holdout, n=200. Train used 8,000 filtered COCO train images, not this val split:

| Method | PSNR | SSIM |
|---|---|---|
| Gray-copy | 25.9680 | 0.9445 |
| ResNet-18 Lab U-Net | 20.4816 | 0.9085 |
| Zhang 2016 DNN | 22.4934 | 0.9327 |

The trained U-Net now colors many scenes, including sky and grass. Zhang is still ahead. Some vivid objects stay wrong: sunflower petals, cut orange flesh, cheese. Gray-copy stays the luminance floor.

## What it does

1. Keep the original training notebooks.
2. Train a ResNet-18 Lab U-Net on a filtered COCO subset. The head classifies 16x16 ab bins, with rare-color weights.
3. Colorize with the trained U-Net or with Zhang 2016 through OpenCV.
4. Score gray-copy, U-Net, and Zhang with PSNR and SSIM.
5. Serve a local Flask demo that compares gray input, the trained U-Net, and Zhang. A temperature slider changes U-Net color strength.

## Run

```powershell
git clone https://github.com/saadamir1/colorify.git
cd colorify
pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m colorify.cli seed
python -m colorify.cli train --epochs 16 --train-n 8000 --size 160
python -m colorify.cli eval --coco-n 200
python -m colorify.cli colorize data/public/gray/eiffel.jpg --method unet
python app.py
pytest -q
```

Open `http://localhost:5001`. The result page shows gray input, the trained U-Net, and Zhang when those weights are present. Lower temperature is stronger color.

Zhang weights download on first use into `models/zhang/` and are not stored in git. OpenCV 4.x is required for the Caffe colorizer. OpenCV 5 removed that importer.

U-Net weights: `models/lab_unet.pt`. Train writes COCO images under `data/raw/`. Those folders are not stored in git.

Kaggle path used in the notebooks: `/kaggle/input/genai-colorify-dataset-version-1/`. For a local notebook run, point the dataloader at your own `gray/` and `color/` folders.

## Limits

- The trained U-Net is still weaker than Zhang on these photos.
- Some saturated objects under-color or take the wrong hue.
- Gray-copy can beat both models on PSNR.
- COCO images and Zhang caffemodel are not bundled.
- Flask demo is local only.
- Public eval photos: [`data/public/SOURCES.md`](data/public/SOURCES.md).

## License

MIT.
