# Sources

Public photos used for the gray-copy baseline. Credit Wikimedia Commons.

| File | Page |
|---|---|
| `fronalpstock.jpg` | https://commons.wikimedia.org/wiki/File:Fronalpstock_big.jpg |
| `eiffel.jpg` | https://commons.wikimedia.org/wiki/File:Tour_Eiffel_Wikimedia_Commons.jpg |
| `sunflower.jpg` | https://commons.wikimedia.org/wiki/File:Sunflower_from_Silesia2.jpg |
| `oranges.jpg` | https://commons.wikimedia.org/wiki/File:Ambersweet_oranges.jpg |

`python -m colorify.cli seed` downloads the thumbs and writes grayscale copies.

The Kaggle Colorify training set is not bundled. Notebook metrics stay in the README as saved run outputs.

Train and COCO holdout use a local subset of HuggingFace `vikhyatk/coco-val`. Those images stay under `data/raw/` and are not committed.

Zhang 2016 weights download at runtime from the public Caffe prototxt / hull points and the LearnOpenCV caffemodel release.
