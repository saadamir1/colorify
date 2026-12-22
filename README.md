# Colorify

Grayscale-to-color image translation with U-Net, ResNet-34, and Pix2Pix. Trained in notebooks on a Kaggle GPU run.

Numbers below are copied from saved notebook outputs.

## Results

| Model | Saved metric |
|---|---|
| U-Net, 30 epochs | Average loss 0.1627. PSNR 8.31 dB. LPIPS 0.8116. CIEDE2000 23.4407 |
| ResNet-34, 30 epochs | Average loss 0.1629. PSNR 8.34 dB. LPIPS 0.8517. CIEDE2000 23.3363 |
| Pix2Pix, 20 epochs | Final G loss 99.9179, D loss 0.0283. PSNR 6.80 dB. LPIPS 0.8926. SSIM 0.1520 |

Lower LPIPS / CIEDE2000 is better. Higher PSNR / SSIM is better. These colorization scores are modest. They are the measured notebook values.

## Models

| Notebook | Architecture |
|---|---|
| `unet-model.ipynb` | U-Net |
| `ResNet.ipynb` | ResNet-34 encoder + decoder |
| `base-gan-pix2pix.ipynb` | Pix2Pix GAN |
| `*-without-finetun*.ipynb` | Same models without pretrained weights |
| `dataloader_code.ipynb` | Shared dataloader |

## Run

```powershell
git clone https://github.com/saadamir1/colorify.git
cd colorify
pip install -r requirements.txt
```

Kaggle path used in the notebooks: `/kaggle/input/genai-colorify-dataset-version-1/`. For a local run, point the dataloader at your own `gray/` and `color/` folders.

## Limits

- No hosted demo.
- Dataset is the Kaggle set named in the notebooks. It is not bundled here.
- Ablation notebooks are included. Not every ablation has a saved PSNR/LPIPS cell.

## License

MIT.
