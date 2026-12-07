# Explainable Traffic Sign Recognition: Simple Models vs CNNs

Can a simple, explainable model recognise speed-limit signs as well as a deep neural network? This project tests that on the German Traffic Sign Recognition Benchmark (GTSRB) and uses SHAP and Grad-CAM++ to look inside the models.

Course project, MSc Human-Centred AI, TU Dublin (HCAIM CA3). This repository holds my notebook. A group report on the same topic was written by a team of four.

## The task
Binary classification: is the sign a **speed-limit sign** or **not**?
The 43 GTSRB classes are grouped into two. Classes 0–5, 7 and 8 are speed limits.

![Sample images](images/sample-images.png)

## What the notebook does
- Loads the GTSRB images, resizes them to 32 × 32 pixels and scales them to 0–1
- Checks the data: the classes are imbalanced (26,429 other signs vs 12,780 speed-limit signs, about 2 to 1) and brightness differs slightly between train and test (KS test, small but significant drift)
- Splits the training data 80% / 20% into train and validation, with the same class balance in both
- **Glass-box models:** Logistic Regression and KNN (k = 5, distance-weighted) on HOG features (324 values per image)
- **Black-box models:** a custom CNN (3 convolution blocks) and MobileNetV2 with transfer learning
- **Compression:** post-training quantisation of MobileNetV2 with TensorFlow Lite
- **Explainability:** SHAP for Logistic Regression and KNN, Grad-CAM++ for the CNN and MobileNetV2, each on 2 correct and 2 wrong predictions
- Tests on the official GTSRB test set (12,630 images: 8,460 other signs, 4,170 speed-limit signs)

![Class distribution](images/class-distribution.png)

## Results

| Model | Accuracy | Sensitivity | Specificity | AUC-ROC |
|---|---|---|---|---|
| HOG + Logistic Regression | **94.89%** | 0.928 | 0.959 | 0.987 |
| HOG + KNN | 94.05% | 0.977 | 0.923 | 0.983 |
| Custom CNN | 71.11% | 0.350 | 0.889 | 0.806 |
| MobileNetV2 | 78.0% | 0.797 | 0.772 | 0.870 |
| MobileNetV2, quantised | 78.4% | 0.805 | 0.774 | 0.873 |

Sensitivity is the share of real speed-limit signs that the model finds. Specificity is the share of other signs that the model leaves alone.

![Model comparison](images/model-comparison.png)

### What I found
- **The simple models won.** HOG features capture the circle and number shapes of the signs very well. Logistic Regression made 345 false alarms and 300 misses on 12,630 test images.
- **The custom CNN missed most speed-limit signs.** Its sensitivity is 0.35, so it finds only about 1 in 3. Its training accuracy stayed near 50% (see the curves below), so this CNN did not train well. The result shows this CNN setup, not CNNs in general.
- **Transfer learning helped.** MobileNetV2 improved on the CNN from 71.1% to 78.0%.
- **Quantisation kept the accuracy** (78.4%) and made the saved model about 75% smaller (figure from the notebook text).

![CNN learning curves](images/cnn-learning-curves.png)

### What the explanations show
- **SHAP (Logistic Regression):** the model uses the area in the middle of the sign. The map is coarse because the HOG features are grouped in a 3 × 3 grid.
- **Grad-CAM++ (CNN):** in these examples the attention is not centred on the sign. It sits partly on the edges and the background. A model can be right for the wrong reason.

![SHAP for Logistic Regression](images/shap-logistic-regression.png)

![Grad-CAM++ for the CNN](images/gradcam-cnn.png)

## Limits
- Images are shrunk to 32 × 32 pixels, so the numbers on the signs are hard to read for the CNN.
- Only two classes (speed limit or not), and only one dataset.
- The deep-learning results change a little each time you train them. An earlier run gave CNN 72.76%, MobileNetV2 78.69% and quantised 79.30%. The two glass-box models give the same result every time.
- This is a study project. It is not safe for real vehicles.

## How to run (Google Colab, free GPU)
1. Open `explainable_traffic_sign_recognition.ipynb` in [Google Colab](https://colab.research.google.com/) (File → Upload notebook).
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Create a free Kaggle account, go to **Settings → API → Create New Token**, and upload the `kaggle.json` file in Colab. The notebook has the three lines for this at the top of the data cell.
4. Click **Runtime → Run all**. The notebook downloads the dataset itself.

Run it on your own computer instead? Use `pip install -r requirements.txt` and change `DATA_DIR` in the notebook.

## Data
German Traffic Sign Recognition Benchmark (GTSRB), downloaded from Kaggle: `[meowmeowmeowmeowmeow/gtsrb-german-traffic-sign](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)`. Original source: Stallkamp et al., Institut für Neuroinformatik, Ruhr-Universität Bochum. Check the licence on the dataset page. The images are not stored in this repository.

## Tech
Python · NumPy · Pandas · Scikit-learn · Scikit-image (HOG) · OpenCV · TensorFlow / Keras · TensorFlow Lite · SHAP · Matplotlib · Seaborn
