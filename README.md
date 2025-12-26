# Spam Detection App

A Flask-based web application that classifies messages as "Spam" or "Ham" (not spam) using machine learning models.

## Features

*   **Real-time Analysis:** Instantly analyze text messages to determine if they are spam.
*   **Dual Model Prediction:** Uses both Naive Bayes and Support Vector Classifier (SVC) models for robust predictions.
*   **Confidence Score:** Displays a confidence percentage for SVC predictions.
*   **User Authentication:** Secure login and registration system.
*   **Session History:** Keeps track of your latest analysis results within the session.

## Technology Stack

*   **Backend:** Python, Flask
*   **Database:** SQLite, SQLAlchemy
*   **Machine Learning:** Scikit-learn, NLTK
*   **Data Processing:** Pandas, NumPy

## Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd <repository_name>
    ```

2.  **Install dependencies:**
    It is recommended to use a virtual environment.
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the application:**
    ```bash
    python app.py
    ```

4.  **Access the app:**
    Open your web browser and go to `http://127.0.0.1:5000`.

## Usage

1.  **Register:** Create a new account on the registration page.
2.  **Login:** Log in with your credentials.
3.  **Analyze:** Enter a message in the text box on the home page and click "Predict".
4.  **View Results:** The application will display whether the message is "SPAM" or "HAM" along with the confidence score.
