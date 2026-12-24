# Discussion

## 22 Dec 2026

- README clone URL and approximate losses replaced with saved notebook metrics.
- Roll numbers removed from notebook headers. Author names kept.

## 23 Dec 2026

- README-only was not enough. Added a metrics CLI, public photo seed, and gray-copy baseline.
- Measured floor on 4 public photos: PSNR 15.6107, SSIM 0.7396.
- Notebook U-Net / Pix2Pix scores stay separate. Weights are still not in the repo.
- Lab U-Net regression collapsed toward gray. Switched to ab-bin classification with rare-color weights.
- Zhang 2016 is the usable colorizer: public PSNR 21.7984, SSIM 0.9352. U-Net public SSIM 0.7290.
- Gray-copy still wins COCO PSNR because luminance is exact.

## 24 Dec 2026

- Stronger train: ImageNet ResNet-18 encoder, 8,000 filtered COCO train images, 16 epochs.
- Public U-Net SSIM rose from 0.7290 to 0.8395. Zhang stays ahead at 0.9352.
- COCO holdout U-Net SSIM is 0.9085. Gray-copy still wins that PSNR floor.
- Sunflower petals and some food colors still fail. Keep that visible.
- Added a local Flask demo and sample strip so the repo is not CLI-only.
- Demo now compares gray | trained U-Net | Zhang, with a temperature slider and download.
- Zhang stays the published baseline. No Zhang fine-tune. Scores unchanged.
- Demo restyled as a warm photo lab: coral action, film swatches, contact-sheet result. Same models.
