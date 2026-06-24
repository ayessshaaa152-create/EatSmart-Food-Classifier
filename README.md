# EatSmart-Food-Classifier
AI Food Calorie Estimator
This project is a Computer Vision-based Food Calorie Estimation System developed using TensorFlow and MobileNetV2. The model classifies food images into 19 food categories and estimates the calorie content of the detected food. The application also provides personalized dietary recommendations using BMR (Basal Metabolic Rate) calculations based on user information such as age, weight, and activity level.

Features
Food image classification using MobileNetV2
Classification of 19 food categories
Calorie estimation for detected food items
Confidence score for predictions
BMR-based calorie recommendations
Health and diet suggestions
User-friendly Streamlit interface
Technologies Used
Python
TensorFlow / Keras
MobileNetV2
OpenCV
Streamlit
NumPy
Matplotlib
Dataset
Food-101 Dataset
Custom selection of 19 food categories
Model Architecture
MobileNetV2 (Pretrained)
GlobalAveragePooling2D
Dense Layer (128 neurons, ReLU)
Dropout (0.3)
Softmax Output Layer
Training Configuration
Transfer Learning
Adam Optimizer
Categorical Crossentropy Loss
Data Augmentation:
Rotation
Zoom
Horizontal Flip
10 Epochs

Nutrition tracking dashboard
Meal history and analytics
