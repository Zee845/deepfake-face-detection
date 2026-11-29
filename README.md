# Deepfake Image Detector (UI version)

A Gradio web app that checks whether a face photo is real or AI-generated. It is a modified version of
[lazycustard/Deepfake-Image-Detection-System](https://github.com/lazycustard/Deepfake-Image-Detection-System)
(GPL-3.0, see `LICENSE` in the original repo).

## What's new compared with the original

- **Adjustable threshold** slider, plus an "Uncertain" band around it instead of forcing a yes/no.
- **Sample images** you can click to try it.
- **Batch tab** to check many files at once.
- **History tab** of recent checks, with a clear button.
- **Feedback** buttons that save whether the model was right, to `feedback.csv`, for tracking accuracy.
- **Bug fix:** training read images with OpenCV (BGR channel order), but the original app passed RGB. The
  app now converts RGB to BGR before prediction, so colours match training.
- Starts without a model and says so, instead of crashing.

## Files

- `web.py`: the server. Serves `index.html` and a small JSON API, and mounts the Gradio UI.
- `index.html`: the interactive page.
- `app.py`: model loading, prediction, and the original Gradio interface.
- `train.py`: local training script (EfficientNetB3). The notebook is the main route on Kaggle.
- `examples/`: four sample images from the original repo.
- `requirements.txt`: packages.

## 1. Train the model on Kaggle

The model is trained from ImageNet starting weights, which the notebook downloads automatically. You do not upload a model file.

1. On Kaggle, create a new notebook and upload `deepfake_140k_training.ipynb`.
2. Settings: Accelerator = GPU T4, Internet = On.
3. Click Add Input and add `ajaysonicu/deepfakefusion-399k-realfake-faces`. Do not add other face datasets, since this one already contains them.
4. Run all cells. Training uses EfficientNetB3 and runs up to 10 epochs. Early stopping may end it sooner.
5. Download `deepfake_cnn.h5` from `/kaggle/working` and put it in this folder, next to `web.py`.

Expect several hours for the full run. See the notebook's notes for details.

## 2. Run the app

This repository includes pre-trained weights (`deepfake_cnn.h5`, `deepfake_cnn_best.h5`) stored with
[Git LFS](https://git-lfs.com), so you can run it without training first. Clone with LFS installed:

```bash
git lfs install
git clone https://github.com/Zee845/deepfake-face-detection.git
cd deepfake-face-detection
pip install -r requirements.txt
python web.py
```

If you skip step 1, the bundled `deepfake_cnn.h5` is used automatically.

Open http://127.0.0.1:7860 for the HTML page (`index.html`): single image, batch, history, feedback.
The original Gradio interface is also available at http://127.0.0.1:7860/gradio (run it on its own with `python app.py`).

`index.html` can't run alone: it needs `web.py` running to use the model. Opening the file directly by
double-clicking shows the page, but it will say the server can't be reached.

## Accuracy warning

The original author reports about 81% validation accuracy after 10 epochs. That test covers one dataset of
faces. It will not reliably detect other generators, non-face images, screenshots, or heavily compressed
photos. Don't use it alone to make claims about a real person.

## Next steps worth trying

- Train longer, or with more data, and compare the feedback log against the model's answers.
- Test on images from a different source than the training set.
- Add a video tab that samples frames.
