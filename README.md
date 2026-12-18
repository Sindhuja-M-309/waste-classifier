# Waste Classification

A machine learning model that detects the type of a piece of waste, so it can be sorted into the right category: **glass**, **metal**,**organic**,**paper** or **plastic**.

This repository contains the full pipeline: training script, saved model, a lightweight TensorFlow Lite version for fast inference, and scripts to run predictions. Automated physical sorting (sensors, a roller and bins) is planned as future work and is not part of this version.

## Why this project

Mixed waste is hard to recycle and ends up in landfills. A reliable way to identify waste type is the first step toward automated segregation at homes, schools and community waste centres. This project focuses on that first step: accurate detection of the waste type.

## What it does

1. Loads an image of a waste item. `[ a live camera frame, whichever detect_waste.py uses]`
2. Runs it through the trained model.
3. Prints the predicted category with its confidence score.

## Classes

The model predicts the classes listed in `labels.txt`:

| Class | Examples |
|-------|----------|
| `Glass` | `glass jar` |
| `Metal` | `Tin` |
| `Organic` | `vegetables` |
| `Paper` | `newspaper` |
| `Plastic` | `plastic bottle` |

## Project structure

| File / folder | Purpose |
|---------------|---------|
| `data/` | Dataset used for training |
| `train_model.py` | Trains the model and saves it as `waste_model.keras` |
| `waste_model.keras` | Trained Keras model |
| `tflite_model.tflite` | TensorFlow Lite version of the model for lightweight inference |
| `tflite_infer.py` | Runs predictions with the TensorFlow Lite model |
| `detect_waste.py` | runs detection on an image or webcam feed |
| `labels.txt` | Glass,Metal,Organic,Paper,Plastic |

## Tech stack

- Python
- TensorFlow / Keras and TensorFlow Lite
- Numpy

## Getting started

### Prerequisites

- Python 3.11 or later 
- pip

### Setup

```
git clone https://github.com/Sindhuja-M-309/waste-classifier.git
cd waste-classifier
```

### Train the model

```
python train_model.py
```

This trains the model on the images in `data/` and writes `waste_model.keras`.

### Run a prediction

```
python detect_waste.py
```

For the lightweight TensorFlow Lite model:

```
python tflite_infer.py
```

## Results

Evaluated on a held-out validation split (20% of the images, never used for training).

| Metric | Value |
|--------|-------|
| Test accuracy | '94%' |
| Validation accuracy | 91.9% |
| Validation images | 1,170 |
| Number of classes | 5 |

Validation images per class: glass 200, metal 164, organic 188, paper 406, plastic 212.
The full dataset has roughly 5,850 images, and paper is the largest class.

## Limitations

- The dataset is uneven: paper has about twice as many images as most other classes.
- Accuracy depends on lighting, background and image quality.
- The model only recognises the five trained classes; other items may be misclassified.
- This version identifies waste type only. It does not sort waste physically.

## Future work

- Add sensors to detect waste type automatically at the point of disposal.
- Build a roller mechanism with separate bins to sort waste physically based on the model's prediction.
- Expand the dataset with more item types and real-world photos to improve accuracy.
- Run the TensorFlow Lite model on a small embedded device.

## Author

Developed by **Sindhuja M**, B.Tech Artificial Intelligence & Data Science, Rajalakshmi Institute of Technology. Inspired by the need for sustainable waste management during the 1M1B internship.

https://public.tableau.com/authoring/wasteclassifier/Dashboard1#1

