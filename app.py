from flask import Flask, render_template, request, redirect, url_for, session, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin, LoginManager, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


app = Flask(__name__)
app.secret_key = 'your-secret-key-here-change-in-production'  # Required for sessions

# Database Configuration
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Login Manager Configuration
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# User Model
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Create tables
with app.app_context():
    db.create_all()

print("Loading models...")
cv = pickle.load(open('cv.pkl', 'rb'))
nb_model = pickle.load(open('nb_model.pkl', 'rb'))


svc_model = pickle.load(open('svc_model_tfidf.pkl', 'rb'))
tfidf = pickle.load(open('tfidf_vectorizer.pkl', 'rb'))

nltk.download('stopwords')


def clean_text(text):
    ps = PorterStemmer()
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    text = text.split()
    text = [ps.stem(word) for word in text if not word in stopwords.words('english')]
    return ' '.join(text)

@app.route('/', methods=['GET'])
@login_required
def home():
    # Get results from session if they exist
    prediction = session.get('prediction')
    svc_prediction = session.get('svc_prediction')
    svc_confidence = session.get('svc_confidence')
    original_text = session.get('original_text')
    
    # Clear session after retrieving (so refresh clears everything)
    session.pop('prediction', None)
    session.pop('svc_prediction', None)
    session.pop('svc_confidence', None)
    session.pop('original_text', None)
    
    return render_template('index.html', 
                           prediction=prediction,
                           svc_prediction=svc_prediction,
                           svc_confidence=svc_confidence,
                           original_text=original_text)

@app.route('/analyze', methods=['POST'])
@login_required
def analyze():
    raw_text = request.form['message']
    
    final_text = clean_text(raw_text)
    
    # Naive Bayes prediction
    vect_text = cv.transform([final_text]).toarray()
    nb_pred = nb_model.predict(vect_text)[0]
    nb_label = "SPAM" if nb_pred == 1 else "HAM"

    # SVC prediction
    svc_vect_text = tfidf.transform([final_text]).toarray()
    svc_pred = svc_model.predict(svc_vect_text)[0]
    svc_label = "SPAM" if svc_pred == 1 else "HAM"
    
    # Get confidence if available
    svc_prob = None
    if hasattr(svc_model, 'predict_proba'):
         try:
            svc_prob = svc_model.predict_proba(svc_vect_text)[0][1]
         except:
            pass

    # Store results in session
    session['prediction'] = nb_label
    session['svc_prediction'] = svc_label
    session['svc_confidence'] = round(svc_prob*100, 2) if svc_prob is not None else None
    session['original_text'] = raw_text
    
    # Redirect to home page (POST-Redirect-GET pattern)
    return redirect(url_for('home'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        user = User.query.filter_by(username=username).first()
        if user:
            flash('Username already exists')
            return redirect(url_for('register'))
        
        new_user = User(username=username, password=generate_password_hash(password, method='pbkdf2:sha256'))
        db.session.add(new_user)
        db.session.commit()
        
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            return redirect(url_for('home'))
        else:
            flash('Invalid username or password')
            return redirect(url_for('login'))
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

if __name__ == '__main__':
    app.run(debug=True)