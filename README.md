# AI Food Calorie Estimator

A Computer Vision system that classifies food images into **19 categories**, estimates calories, and gives personalized dietary recommendations using **BMR calculations**.
## Features
- Food classification via **MobileNetV2** (Transfer Learning)
- Calorie estimation with confidence scores
- BMR-based health & diet suggestions
- User-friendly **Streamlit** interface

## Tech Stack
`Python` `TensorFlow/Keras` `MobileNetV2` `OpenCV` `Streamlit` `NumPy`

## Dataset
Food-101 — custom subset of 19 categories
## Model
MobileNetV2 → GlobalAveragePooling2D → Dense(128, ReLU) → Dropout(0.3) → Softmax

Trained with Adam optimizer, Categorical Crossentropy, Data Augmentation — 10 Epochs

## Future Plans
- Multi-food detection (YOLO)
- Real-time webcam support
- Nutrition tracking dashboard
- Meal history & analytics
