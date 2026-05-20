# 🎯 Social Media Ad Click Prediction

> Predicting whether a user will click on a social media ad — using Logistic Regression with a Streamlit dashboard.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)

---

## 📌 Project Overview

This project builds a machine learning model that predicts ad click behavior across social media platforms (Facebook, Instagram, Twitter). It analyzes 9 user and ad-level features across **50,000 interactions** to determine whether a user will click an ad — achieving **95%+ model accuracy**.

An interactive **Streamlit web app** (AdClick Predictor Pro) lets you adjust ad parameters in real time and instantly see click probability predictions with smart optimization recommendations.

---

## 🚀 Live Demo Features

| Tab | What It Does |
|-----|-------------|
| 🎯 **Predict Click** | Input user demographics & ad specs → get click probability + confidence score |
| 📊 **Dataset View** | Filter and explore the 50,000-row dataset with download option |
| 📈 **Visualizations** | Interactive charts — click rate by age, platform, device, time spent |
| 📚 **Insights** | Top-performing segments, ROI recommendations, and key findings |

---

## 🧠 Model Details

| Parameter | Value |
|-----------|-------|
| Algorithm | Logistic Regression |
| Training Samples | 40,000 |
| Test Samples | 10,000 |
| Max Iterations | 1,000 |
| Random State | 42 |
| Features Used | 9 |

### 📊 Performance Metrics

| Metric | Score |
|--------|-------|
| ✅ Accuracy | **95%+** |
| ⚡ Precision | **95%+** |
| 🔍 Recall | **95%+** |
| 📈 F1-Score | **95%+** |

> Metrics are calculated dynamically at runtime from the trained model.

---

## 🗂️ Features Used

| Feature | Description | Values |
|---------|-------------|--------|
| `age` | User age | 18 – 60 |
| `gender` | User gender | 0 = Male, 1 = Female |
| `time_spent` | Seconds spent on the ad | 1 – 60 |
| `has_video` | Ad contains video | 0 = No, 1 = Yes |
| `has_discount` | Ad has a discount offer | 0 = No, 1 = Yes |
| `platform` | Social media platform | 0 = Facebook, 1 = Instagram, 2 = Twitter |
| `device` | User's device | 0 = Mobile, 1 = Desktop, 2 = Tablet |
| `prev_clicks` | Previous ads clicked by user | 0 – 20 |
| `ad_position` | Position of ad on screen | 0 = Top, 1 = Middle, 2 = Bottom |

**Target:** `clicked` → 0 (No) or 1 (Yes)

---

## 📁 Project Structure

```
📦 Social-Media-Ad-Click-Prediction
 ┣ 📄 app.py                  # Streamlit web app (AdClick Predictor Pro)
 ┣ 📄 train.py                # Model training script
 ┣ 📄 test.py                 # Model evaluation & confusion matrix
 ┣ 📄 data.py                 # Synthetic dataset generation (50,000 samples)
 ┣ 📊 social_media_ads.csv    # Generated dataset
 ┣ 🤖 ad_click_model.pkl      # Trained Logistic Regression model
 ┣ ⚖️ scaler.pkl              # Fitted StandardScaler
 ┗ 📄 README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/parth-visualize/Social-Media-Ad-Click-Prediction-using-logistic-regression.git
cd Social-Media-Ad-Click-Prediction-using-logistic-regression
```

### 2. Install dependencies
```bash
pip install streamlit pandas numpy scikit-learn joblib plotly
```

### 3. (Optional) Regenerate dataset & retrain model
```bash
python data.py       # Generate social_media_ads.csv
python train.py      # Train model → saves ad_click_model.pkl & scaler.pkl
python test.py       # Evaluate model performance
```

### 4. Run the Streamlit app
```bash
streamlit run app.py
```

---

## 💡 Key Insights from the Model

- 🏆 **Instagram + Mobile** is the highest-performing segment
- 🎬 Ads **with video** see significantly higher click rates
- 🏷️ **Discount offers** are the single strongest predictor of clicks
- 📍 **Top-positioned** ads outperform middle and bottom placements
- 👥 Users aged **18–25** click more than older demographics
- 🔁 Users with **high previous click history** are far more likely to click again

---

## 📦 Tech Stack

- **Python** — Core language
- **Scikit-learn** — Logistic Regression, StandardScaler, metrics
- **Pandas & NumPy** — Data manipulation
- **Streamlit** — Interactive web application
- **Plotly** — Interactive visualizations
- **Joblib** — Model serialization

---

## 👨‍💻 Author

**Parth** — Data Analyst & ML Enthusiast

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/parth-ba7400384/)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat&logo=github&logoColor=white)](https://github.com/parth-visualize)
[![Gmail](https://img.shields.io/badge/Gmail-D14836?style=flat&logo=gmail&logoColor=white)](mailto:parthverma358@gmail.com)

---

> ⭐ If you found this project useful, consider starring the repo!
