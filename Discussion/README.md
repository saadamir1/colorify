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
