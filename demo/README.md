# MicroSteel Streamlit demo

This folder adds a local Streamlit inference interface to the existing MicroSteel project.
It does **not** train models. It loads the saved checkpoints and runs prediction on an uploaded image.

## 1. Expected project structure

Place this `demo/` folder at the root of your existing project:

```text
microsteel-rare-class-segmentation/
├── configs/
│   ├── config.yaml
│   └── config_personC.yaml
├── src/
│   ├── inference/predict.py
│   ├── models/
│   ├── patching/
│   └── eval/
├── combined_comparison/
│   └── candidate_checkpoints/
│       ├── Type_I/
│       │   └── I-DL-BOTH.pt
│       ├── Type_II/
│       │   └── II-AUN-L.pt
│       └── Type_III/
│           └── III-AUN-L.pt
└── demo/
    ├── app.py
    ├── inference.py
    └── requirements.txt
```

The Type-I and Type-III checkpoint names follow the selected candidates from the project discussion.

## 2. Put the Type-II checkpoint in the expected location

From Person A's ZIP, copy:

`experiment_results/II-AUN-L/training_run/best_checkpoint.pt`

to:

`combined_comparison/candidate_checkpoints/Type_II/II-AUN-L.pt`

Create the `Type_II` folder if it does not exist.

If your Type-I or Type-III checkpoint filenames differ, edit the `CHECKPOINTS` dictionary near the top of `demo/inference.py`.

## 3. Install dependencies

Open the project root in VS Code, then open its terminal.

Windows:
```powershell
py -m venv .venv
.venv\Scripts\activate
py -m pip install --upgrade pip
py -m pip install -r demo/requirements.txt
```

macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r demo/requirements.txt
```

If the main project already has a root `requirements.txt`, install that as well if it contains additional dependencies required by `src/`.

Install the PyTorch build appropriate for your machine if the generic `torch` installation is unsuitable. CPU inference is supported; a GPU is not required.

## 4. Run the app

From the **project root** (the folder containing `src/`, `configs/`, and `demo/`):

```bash
streamlit run demo/app.py
```

Streamlit will print a local address, usually `http://localhost:8501`. Open it in your browser.

## 5. Notes

- The app uses the existing `src.inference.predict.load_trained_predict_fn` interface.
- It uses 256 × 256 patches and stride 128, then reconstructs overlapping predictions.
- Images smaller than 256 pixels in either dimension are padded for inference; the returned mask is cropped back to the original image size.
- Images are converted to grayscale, matching the project's inference input convention.
- The class distribution shown is predicted pixel area, not ground-truth evaluation.
- The Type-II candidate is preliminary. The provided test summary had only three evaluated images, and classes FeTiB and Fe2B were absent from those test images.
