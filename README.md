# smart-attendance-system
Smart Attendance System is an application built for taking attendance in real-time just with one click.
## Workflow
Steps
1. Webcam
2. Graphics
3. Encoding Generator
4. Face Recognition
5. Database Setup
6. Add data to database
7. Add images to database
8. Real-time database update
9. Limit number of attendance per day
## Transfer Learing [Trial]
The best and most effective approach is Transfer Learning using a pre-trained deep learning model. We can leverage a powerful model that has already been trained on millions of faces. [FaceNet](https://devlibrary.withgoogle.com/products/ml/repos/huan-node-facenet)
### Transfer Learning with FaceNet
The core idea is to use a pre-trained model not for classification, but as a highly sophisticated feature extractor. It will capture every face and describe it with a unique set of 128 numbers. This numerical description is called an "embedding."
#### Step 1: Choose a Pre-trained Model (FaceNet)
#### Step 2: Generate Embeddings for Your Dataset
#### Step 3: Train a Simple Classifier
## Why not classical models?
Models like **LBPHFaceRecognizer** are an option and don't require a GPU. However, their accuracy on real-world photos with variations in lighting, pose, and expression is significantly lower than the transfer learning approach. We can use them only if we're working in a highly controlled environment with limited computational resources.
## Custom Dataset
[Uzbek faces dataset for face recognition](https://huggingface.co/datasets/IlhomRustamov/Uzbek-faces-dataset-for-face-recognition)
