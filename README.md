# Colorify

Grayscale-to-color image translation. The original Kaggle notebooks train U-Net, ResNet-34, and Pix2Pix. This repo now also ships a runnable metrics CLI and a measured gray-copy baseline on public photos.

Notebook scores and the new baseline are different runs. They are not mixed.

## Notebook results

Saved Kaggle outputs:

| Model | Saved metric |
|---|---|
| U-Net, 30 epochs | Average loss 0.1627. PSNR 8.31 dB. LPIPS 0.8116. CIEDE2000 23.4407 |
| ResNet-34, 30 epochs | Average loss 0.1629. PSNR 8.34 dB. LPIPS 0.8517. CIEDE2000 23.3363 |
| Pix2Pix, 20 epochs | Final G loss 99.9179, D loss 0.0283. PSNR 6.80 dB. LPIPS 0.8926. SSIM 0.1520 |

Lower LPIPS / CIEDE2000 is better. Higher PSNR / SSIM is better. Those colorization scores are modest.

## Measured baseline

Gray-copy baseline: convert a public color photo to grayscale, then copy L into R, G, and B. Score against the original color photo.

Last local run: 4 Wikimedia Commons photos.

| Check | Result | n |
|---|---|---|
| Mean PSNR | 15.6107 dB | 4 |
| Mean SSIM | 0.7396 | 4 |

This is a floor, not a trained colorizer. A useful model should beat this on the same photos.

## What it does

1. Keep the original training notebooks.
2. Download a small public photo set.
3. Score any prediction against a color reference with PSNR and SSIM.
4. Write the gray-copy baseline as a runnable command.

## Run

```powershell
git clone https://github.com/saadamir1/colorify.git
cd colorify
pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m colorify.cli seed
python -m colorify.cli eval
python -m colorify.cli score pred.jpg data/public/color/oranges.jpg
pytest -q
```

Kaggle path used in the notebooks: `/kaggle/input/genai-colorify-dataset-version-1/`. For a local notebook run, point the dataloader at your own `gray/` and `color/` folders.

## Limits

- Trained U-Net / Pix2Pix weights are not in this GitHub repo.
- No hosted demo.
- The Kaggle training set is not bundled.
- Public eval photos: [`data/public/SOURCES.md`](data/public/SOURCES.md).

## License

MIT.
