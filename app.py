from flask import Flask, render_template, request, redirect, url_for, flash
from pathlib import Path
import sqlite3, json
from datetime import datetime
from ai_agent import SmartGuideAgent

BASE = Path(__file__).resolve().parent
DB = BASE / 'smartguide.db'
app = Flask(__name__)
app.secret_key = 'smartguide-local-demo-key'
agent = SmartGuideAgent(BASE / 'models' / 'category_model.joblib', BASE / 'data' / 'training_data.csv')

def connect():
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row
    return db

def init_db():
    with connect() as db:
        db.execute('''CREATE TABLE IF NOT EXISTS plans (
            id INTEGER PRIMARY KEY AUTOINCREMENT, problem TEXT NOT NULL, category TEXT,
            goal TEXT, days INTEGER, recommendation TEXT, steps TEXT, created_at TEXT)''')
        db.execute('''CREATE TABLE IF NOT EXISTS progress (
            id INTEGER PRIMARY KEY AUTOINCREMENT, plan_id INTEGER NOT NULL,
            step_index INTEGER NOT NULL, done INTEGER DEFAULT 0,
            UNIQUE(plan_id, step_index), FOREIGN KEY(plan_id) REFERENCES plans(id))''')

@app.route('/')
def index():
    with connect() as db:
        total = db.execute('SELECT COUNT(*) FROM plans').fetchone()[0]
        recent = db.execute('SELECT * FROM plans ORDER BY id DESC LIMIT 5').fetchall()
    return render_template('index.html', total=total, recent=recent)

@app.route('/analyze', methods=['POST'])
def analyze():
    problem = request.form.get('problem', '').strip()
    goal = request.form.get('goal', '').strip()
    try:
        days = max(1, min(365, int(request.form.get('days', '14'))))
    except ValueError:
        days = 14
    if len(problem) < 10:
        flash('Please describe your problem in at least 10 characters.', 'error')
        return redirect(url_for('index'))
    result = agent.create_plan(problem, goal, days)
    with connect() as db:
        cur = db.execute('''INSERT INTO plans(problem,category,goal,days,recommendation,steps,created_at)
            VALUES(?,?,?,?,?,?,?)''', (problem, result['category'], goal, days,
            result['recommendation'], json.dumps(result['steps']), datetime.now().strftime('%d %b %Y, %I:%M %p')))
        plan_id = cur.lastrowid
        for i, _ in enumerate(result['steps']):
            db.execute('INSERT OR IGNORE INTO progress(plan_id,step_index,done) VALUES(?,?,0)', (plan_id, i))
    return redirect(url_for('plan', plan_id=plan_id))

@app.route('/plan/<int:plan_id>')
def plan(plan_id):
    with connect() as db:
        p = db.execute('SELECT * FROM plans WHERE id=?', (plan_id,)).fetchone()
        if not p:
            return 'Plan not found', 404
        progress = db.execute('SELECT step_index,done FROM progress WHERE plan_id=? ORDER BY step_index', (plan_id,)).fetchall()
    steps = json.loads(p['steps'])
    done = {r['step_index']: bool(r['done']) for r in progress}
    completed = sum(done.values())
    percent = round(completed / max(len(steps), 1) * 100)
    return render_template('plan.html', p=p, steps=steps, done=done, percent=percent, completed=completed)

@app.route('/toggle/<int:plan_id>/<int:step_index>', methods=['POST'])
def toggle(plan_id, step_index):
    with connect() as db:
        row = db.execute('SELECT done FROM progress WHERE plan_id=? AND step_index=?', (plan_id, step_index)).fetchone()
        if row:
            db.execute('UPDATE progress SET done=? WHERE plan_id=? AND step_index=?', (0 if row['done'] else 1, plan_id, step_index))
    return redirect(url_for('plan', plan_id=plan_id))

@app.route('/history')
def history():
    with connect() as db:
        plans = db.execute('SELECT * FROM plans ORDER BY id DESC').fetchall()
    return render_template('history.html', plans=plans)

@app.route('/about')
def about():
    return render_template('about.html')

if __name__ == '__main__':
    init_db()
    app.run(debug=True)
