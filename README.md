# 🐶 Dog Breed Identification using Transfer Learning

## 👨‍💻 Team

**Team Lead:** D HITHESH
**Team Member:** T DEEKSHITHA 

---

## 📌 Project Overview

This project identifies the breed of a dog from an uploaded image using **Transfer Learning with MobileNetV2 and TensorFlow**.
A Flask web application allows users to upload an image and receive the predicted breed in real time.

---

## 🚀 Features

* Image upload via web interface
* Transfer Learning using MobileNetV2
* Real-time breed prediction
* Simple Flask deployment
* User-friendly UI

---

## 🧠 Technologies Used

* Python 3.10
* TensorFlow / Keras
* MobileNetV2 (Pretrained)
* Flask
* HTML/CSS
* NumPy
* Pandas

---

## 📁 Project Structure

```
Dog-Breed-Identification/
│
├── data/
├── model/
│   ├── dogbreed.h5
│   └── class_names.json
│
├── static/uploads/
├── templates/
│   ├── index.html
│   └── result.html
│
├── screenshots/
│   ├── home_page.png
│   ├── output_1.png
│   └── output_2.png
│
├── app.py
├── create_model.py
├── requirements.txt
└── README.md
```

---

## ⚙️ How to Run

### 1️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Train the model (first time only)

```bash
python create_model.py
```

### 3️⃣ Run Flask app

```bash
python app.py
```

### 4️⃣ Open browser

```
http://127.0.0.1:5000
```

---

## 🖼️ Output Screenshots

### Home Page

![Home](screenshots/home_page.png)

### Prediction Example 1

![Output1](screenshots/output_1.png)

### Prediction Example 2

![Output2](screenshots/output_2.png)

---

## 🎥 Demo Video

The project demo video will be available in the `demo/` folder.

(Currently preview image is provided.)


## ⚠️ Note

* Model accuracy depends on training data
* Predictions may vary for unclear images
* This project is for educational purposes

---

## 📌 Future Improvements

* Improve model accuracy
* Add confidence score
* Deploy to cloud (Render/Heroku)
* Better UI styling

---

## ⭐ Acknowledgement

This project was developed as part of academic learning in Deep Learning and Computer Vision.

---

✨ **Developed by Hithesh & Deekshitha**
