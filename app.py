import os
import numpy as np
import joblib
from functools import wraps
from datetime import datetime, timedelta
from flask import Flask, render_template, redirect, url_for, request, flash, abort
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin, login_user, LoginManager, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from textblob import TextBlob
import speech_recognition as sr
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['SECRET_KEY'] = 'KeepWiseSecretKey2026'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///keepwise_v2.db' 

# Upload Config
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'static', 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Load Brain
try:
    model = joblib.load('retention_model.pkl')
except:
    model = None

# --- MODELS ---
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(256), nullable=False) 
    role = db.Column(db.String(50), nullable=False) # 'admin', 'manager', 'employee'
    
    # Hierarchy & Dept
    manager_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    department = db.Column(db.String(50), nullable=True)

    def set_password(self, password):
        self.password = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password, password)

class EmployeeData(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    
    # Profile Details
    designation = db.Column(db.String(100), default="Junior Associate")
    joining_date = db.Column(db.DateTime, default=datetime.utcnow)
    mobile = db.Column(db.String(15), default="+91 98765 43210")
    location = db.Column(db.String(50), default="Pune, India")
    
    # Operational Data
    number_project = db.Column(db.Integer, default=2)
    average_montly_hours = db.Column(db.Integer, default=160)
    time_spend_company = db.Column(db.Integer, default=1)
    last_evaluation = db.Column(db.Float, default=0.5)
    
    # AI Data
    satisfaction_level = db.Column(db.Float, default=0.5)
    work_accident = db.Column(db.Integer, default=0)
    promotion_last_5years = db.Column(db.Integer, default=0)
    risk_score = db.Column(db.Float, default=0.0)
    avg_sentiment = db.Column(db.Float, default=0.0)
    recommendation = db.Column(db.String(100), default="Analyzing...")

class SentimentLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    log_text = db.Column(db.Text)
    sentiment_score = db.Column(db.Float)
    source = db.Column(db.String(50))
    date = db.Column(db.DateTime, default=db.func.current_timestamp())

class KudosLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    sender_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    receiver_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    badge = db.Column(db.String(50))
    message = db.Column(db.String(200))
    date = db.Column(db.DateTime, default=db.func.current_timestamp())

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- HELPERS ---
def role_required(roles):
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if not current_user.is_authenticated:
                return redirect(url_for('login'))
            if current_user.role not in roles:
                flash("⛔ Access Denied.", "danger")
                return redirect(url_for('index'))
            return f(*args, **kwargs)
        return decorated_function
    return decorator

def analyze_sentiment(text):
    try: return TextBlob(text).sentiment.polarity
    except: return 0.0

def transcribe_audio(filepath):
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(filepath) as source:
            audio_data = recognizer.record(source)
            return recognizer.recognize_google(audio_data)
    except: return ""

def get_ai_recommendation(emp):
    if emp.average_montly_hours > 250: return "Burnout: Mandate Time Off"
    if emp.avg_sentiment < -0.2: return "Disengaged: Schedule 1:1"
    if emp.time_spend_company > 4 and emp.promotion_last_5years == 0: return "Stagnation: Discuss Career"
    if emp.risk_score < 0.5: return "Retain: Keep engaging"
    return "Monitor Closely"

# --- ROUTES ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            login_user(user)
            if user.role == 'admin': return redirect(url_for('admin_dashboard'))
            elif user.role == 'manager': return redirect(url_for('manager_dashboard'))
            else: return redirect(url_for('employee_dashboard'))
        else:
            flash("Invalid credentials.", "danger")
    return render_template('login.html')

# 1. HR ADMIN DASHBOARD (UPDATED)
@app.route('/admin', methods=['GET', 'POST']) # Added POST for adding managers
@login_required
@role_required(['admin'])
def admin_dashboard():
    
    # Logic to Add Manager
    if request.method == 'POST' and 'add_manager' in request.form:
        username = request.form.get('username')
        department = request.form.get('department')
        designation = request.form.get('designation')
        mobile = request.form.get('mobile')
        location = request.form.get('location')
        
        if User.query.filter_by(username=username).first():
            flash("User already exists.", "warning")
        else:
            try:
                # Create Manager User (Role='manager')
                new_mgr = User(username=username, role='manager', department=department, manager_id=current_user.id)
                new_mgr.set_password('manager123') # Default Pass for Managers
                db.session.add(new_mgr)
                db.session.commit()
                
                # Create Manager Profile Data
                new_data = EmployeeData(
                    user_id=new_mgr.id, 
                    designation=designation, 
                    mobile=mobile, 
                    location=location, 
                    joining_date=datetime.now(),
                    number_project=0, # Managers oversee, initial 0
                    average_montly_hours=160
                )
                db.session.add(new_data)
                db.session.commit()
                flash(f"Manager Created! User: {username} | Pass: manager123", "credential")
            except Exception as e:
                db.session.rollback()
                flash(f"Error: {str(e)}", "danger")

    # Fetch All Data for Dashboard
    employees = EmployeeData.query.all()
    high_risk_count = 0
    low_risk_count = 0
    
    for emp in employees:
        user_obj = User.query.get(emp.user_id)
        emp.role_display = user_obj.role.capitalize()
        emp.dept_display = user_obj.department
        
        logs = SentimentLog.query.filter_by(user_id=emp.user_id).all()
        if logs: emp.avg_sentiment = float(np.mean([log.sentiment_score for log in logs]))
        else: emp.avg_sentiment = 0.0
            
        base_risk = 0.1
        if emp.average_montly_hours > 260: base_risk = 0.95
        elif emp.average_montly_hours > 240: base_risk = 0.75
        elif model:
            features = np.array([[
                emp.satisfaction_level, emp.last_evaluation, emp.number_project,
                emp.average_montly_hours, emp.time_spend_company, 
                emp.work_accident, emp.promotion_last_5years
            ]])
            base_risk = model.predict_proba(features)[0][1]

        if emp.avg_sentiment < -0.2: base_risk += 0.2
        emp.risk_score = min(base_risk, 1.0)
        emp.recommendation = get_ai_recommendation(emp)
        
        if emp.risk_score > 0.5: high_risk_count += 1
        else: low_risk_count += 1
            
    db.session.commit()
    return render_template('dashboard.html', employees=employees, high=high_risk_count, low=low_risk_count)

# 2. MANAGER DASHBOARD
@app.route('/manager', methods=['GET', 'POST'])
@login_required
@role_required(['manager'])
def manager_dashboard():
    my_data = EmployeeData.query.filter_by(user_id=current_user.id).first()
    if not my_data: 
        my_data = type('obj', (object,), {'designation': 'Manager', 'mobile': '', 'location': '', 'joining_date': datetime.now()})

    if request.method == 'POST':
        if 'add_employee' in request.form:
            username = request.form.get('username')
            designation = request.form.get('designation')
            mobile = request.form.get('mobile')
            location = request.form.get('location')
            projects = int(request.form.get('projects') or 2)
            hours = int(request.form.get('hours') or 160)
            
            if User.query.filter_by(username=username).first():
                flash("User already exists.", "warning")
            else:
                try:
                    new_user = User(username=username, role='employee', manager_id=current_user.id, department=current_user.department)
                    new_user.set_password('123') 
                    db.session.add(new_user)
                    db.session.commit()
                    
                    new_data = EmployeeData(
                        user_id=new_user.id, number_project=projects, average_montly_hours=hours,
                        designation=designation, mobile=mobile, location=location, joining_date=datetime.now()
                    )
                    db.session.add(new_data)
                    db.session.commit()
                    flash(f"User Created! Credentials -> Username: {username} | Password: 123", "credential")
                except Exception as e:
                    db.session.rollback()
                    flash(f"Error: {str(e)}", "danger")

        elif 'update_profile' in request.form:
            data_to_update = EmployeeData.query.filter_by(user_id=current_user.id).first()
            if data_to_update:
                data_to_update.mobile = request.form.get('mobile')
                data_to_update.location = request.form.get('location')
                db.session.commit()
                flash("Your profile updated successfully.", "success")
                return redirect(url_for('manager_dashboard'))

    my_team_users = User.query.filter_by(manager_id=current_user.id).all()
    team_data = []
    for member in my_team_users:
        data = EmployeeData.query.filter_by(user_id=member.id).first()
        if data:
            team_data.append({
                "name": member.username, "projects": data.number_project,
                "hours": data.average_montly_hours, "designation": data.designation
            })

    return render_template('manager_dashboard.html', team=team_data, user=current_user, my_data=my_data)

# 3. EMPLOYEE PORTAL
@app.route('/employee', methods=['GET', 'POST'])
@login_required
@role_required(['employee'])
def employee_dashboard():
    emp_data = EmployeeData.query.filter_by(user_id=current_user.id).first()

    if request.method == 'POST':
        if 'send_kudos' in request.form:
            receiver_id = request.form.get('receiver_id')
            badge = request.form.get('badge')
            message = request.form.get('message')
            db.session.add(KudosLog(sender_id=current_user.id, receiver_id=receiver_id, badge=badge, message=message))
            db.session.commit()
            flash("🎉 Kudos sent successfully!", "success")
        
        elif 'update_profile' in request.form:
            if emp_data:
                emp_data.mobile = request.form.get('mobile')
                emp_data.location = request.form.get('location')
                db.session.commit()
                flash("✅ Profile updated successfully.", "success")
        
        elif 'daily_log' in request.form or 'audio_log' in request.files:
            text_input = request.form.get('daily_log')
            audio_file = request.files.get('audio_log')
            final_text = ""
            if audio_file and audio_file.filename != '':
                filename = secure_filename(audio_file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                audio_file.save(filepath)
                final_text = transcribe_audio(filepath)
            elif text_input:
                final_text = text_input
            if final_text:
                score = analyze_sentiment(final_text)
                db.session.add(SentimentLog(user_id=current_user.id, log_text=final_text, sentiment_score=score, source="Input"))
                db.session.commit()
                flash("Log recorded successfully.", "success")

    user_logs = SentimentLog.query.filter_by(user_id=current_user.id).order_by(SentimentLog.date.asc()).all()
    dates = [log.date.strftime('%Y-%m-%d') for log in user_logs[-7:]] 
    scores = [log.sentiment_score for log in user_logs[-7:]]
    teammates = User.query.filter_by(manager_id=current_user.manager_id).filter(User.id != current_user.id).all()
    my_kudos = KudosLog.query.filter_by(receiver_id=current_user.id).all()
    for k in my_kudos:
        sender = User.query.get(k.sender_id)
        k.sender_name = sender.username if sender else "Unknown"

    return render_template('employee_view.html', user=current_user, emp_data=emp_data, dates=dates, scores=scores, teammates=teammates, my_kudos=my_kudos)

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))

# --- SEED SYSTEM ---
def seed_system():
    if not User.query.filter_by(username='admin').first():
        admin = User(username='admin', role='admin')
        admin.set_password('admin123')
        db.session.add(admin)
        
        manager = User(username='manager', role='manager', department='Engineering')
        manager.set_password('manager123')
        db.session.add(manager)
        db.session.commit()

        m_data = EmployeeData(user_id=manager.id, number_project=8, average_montly_hours=200, designation="Director", location="New York", joining_date=datetime.now()-timedelta(days=1000))
        db.session.add(m_data)

        e1 = User(username='sarah', role='employee', manager_id=manager.id, department='Engineering')
        e1.set_password('123')
        db.session.add(e1)
        db.session.commit()
        
        d1 = EmployeeData(user_id=e1.id, number_project=5, average_montly_hours=260, designation="Senior Dev", joining_date=datetime.now()-timedelta(days=730), location="Bangalore")
        db.session.add(d1)
        db.session.commit()
        
        print("✅ KeepWise 2.0: Hierarchy & Data Initialized.")

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        seed_system()
    app.run(debug=True)