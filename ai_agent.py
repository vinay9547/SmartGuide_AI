"""SmartGuide: local ML classification plus goal-specific decision/action planning.
The classifier predicts a broad category; intent rules choose a plan for the actual request.
"""
from pathlib import Path
import csv

CATEGORIES = ['Education', 'Career', 'Productivity', 'Projects', 'Personal Finance']
KEYWORDS = {
    'Education': ['study', 'exam', 'subject', 'learn', 'college', 'assignment', 'marks', 'course', 'revision', 'understand'],
    'Career': ['career', 'job', 'resume', 'cv', 'interview', 'internship', 'skill', 'placement', 'linkedin', 'portfolio'],
    'Productivity': ['time', 'schedule', 'habit', 'procrastination', 'routine', 'focus', 'manage', 'organize', 'overwhelmed'],
    'Projects': ['project', 'app', 'website', 'build', 'develop', 'prototype', 'dataset', 'model', 'presentation'],
    'Personal Finance': ['budget', 'money', 'saving', 'expense', 'spend', 'finance', 'cost', 'income'],
}

# Each intent has its own recommendation and concrete action sequence.
INTENTS = [
    ('internship', 'Career', ['internship', 'intern', 'internships'],
     'Prepare for internships by choosing relevant roles, building evidence of skills, and applying to suitable openings.', [
        ('Choose internship roles', 'Find 5 internship descriptions in AI/ML, data science, or Python development. Note the repeated requirements.', 'High'),
        ('Match your current skills', 'Rate yourself in Python, SQL, statistics, machine learning, Git, and communication. Identify the three biggest gaps.', 'High'),
        ('Practise the missing skills', 'Complete small exercises in your top skill gaps. Save your notebooks and explain what each result means.', 'High'),
        ('Build one relevant portfolio project', 'Create a small end-to-end project, add a clear README, screenshots, dataset source, and your own contribution.', 'High'),
        ('Prepare and apply', 'Tailor your one-page resume, practise project explanations, and submit targeted applications. Track company, role, date, and status.', 'Medium')]),
    ('resume', 'Career', ['resume', 'cv', 'curriculum vitae'],
     'Create a focused, evidence-based resume that makes your skills and project contributions easy to evaluate.', [
        ('Choose the target role', 'Select one target role and collect 3 suitable internship or entry-level job descriptions.', 'High'),
        ('Collect evidence', 'List education, technical skills, projects, measurable results, certifications, and relevant activities.', 'High'),
        ('Rewrite project bullets', 'For each project, describe the problem, tools, what you implemented, and the result. Avoid unsupported claims.', 'High'),
        ('Build and format the resume', 'Create a concise one-page resume with clear sections, consistent formatting, and role-relevant keywords.', 'Medium'),
        ('Review and tailor', 'Check spelling, links, readability, and alignment with each role before submitting a tailored copy.', 'Medium')]),
    ('interview', 'Career', ['interview', 'technical round', 'hr round', 'mock interview'],
     'Prepare for interviews through focused revision, structured answers, and repeated practice.', [
        ('Identify interview type', 'List the target role and likely rounds: aptitude, Python/SQL, ML fundamentals, projects, and HR.', 'High'),
        ('Prepare core concepts', 'Revise Python, data structures, SQL, statistics, and ML concepts most relevant to the role.', 'High'),
        ('Prepare project explanations', 'Practise explaining each project: problem, dataset, approach, model choice, evaluation, limitations, and your contribution.', 'High'),
        ('Practise aloud', 'Complete at least two timed mock interviews and record questions you could not answer clearly.', 'Medium'),
        ('Review weak areas', 'Correct mistakes, prepare concise examples for behavioural questions, and prepare questions for the interviewer.', 'Medium')]),
    ('learn_skill', 'Career', ['learn python', 'learn machine learning', 'learn ml', 'learn sql', 'learn deep learning', 'learn data science', 'learn programming', 'learn a skill', 'improve my skills', 'new skill', 'communication skills', 'soft skills', 'public speaking', 'problem solving'],
     'Learn one job-relevant skill through a small sequence of concepts, practice, and a demonstrable mini-project.', [
        ('Choose one skill and outcome', 'Choose one skill (for example Python, SQL, statistics, or machine learning) and define what you should be able to build or solve.', 'High'),
        ('Learn the foundations', 'Study the core concepts from one structured free course or documentation source. Make short notes in your own words.', 'High'),
        ('Practise with exercises', 'Solve 5–10 small exercises without copying solutions. Record errors and concepts that need review.', 'High'),
        ('Apply the skill', 'Build a mini-project or analysis that uses the skill on a small, understandable dataset or practical task.', 'Medium'),
        ('Show and review your work', 'Publish the code with a README, explain your decisions, and list the next concepts to learn.', 'Medium')]),
    ('job_search', 'Career', ['find a job', 'get a job', 'job search', 'placement', 'apply for jobs', 'career opportunity'],
     'Run a targeted job search rather than sending the same application everywhere.', [
        ('Define target roles', 'Choose up to two role titles and list preferred locations, work modes, and eligibility requirements.', 'High'),
        ('Prepare application materials', 'Update your resume, GitHub/portfolio, LinkedIn headline, and a short role-specific introduction.', 'High'),
        ('Build a target list', 'Find 15 relevant companies or openings and record required skills, deadlines, and application links.', 'High'),
        ('Tailor and submit applications', 'Match your strongest evidence to each opening and submit accurate, customized applications.', 'Medium'),
        ('Follow up and improve', 'Track responses, follow up politely when appropriate, and use interview feedback to improve your next application.', 'Medium')]),
    ('exam', 'Education', ['exam', 'semester', 'test', 'finals', 'revision', 'prepare for'],
     'Prepare for the exam by prioritizing syllabus coverage, active recall, and timed practice.', [
        ('Map the syllabus', 'List every unit, exam date, topic weight, and available study resource.', 'High'),
        ('Diagnose weak topics', 'Attempt a short set of questions and rank topics by difficulty and importance.', 'High'),
        ('Create a daily timetable', 'Allocate realistic study blocks, breaks, and revision slots to the highest-priority topics.', 'High'),
        ('Practise actively', 'Use problem-solving, flashcards, and past papers instead of only rereading notes.', 'Medium'),
        ('Take a timed mock test', 'Complete a timed paper, review every mistake, and revise the weakest areas.', 'Medium')]),
    ('project_build', 'Projects', ['build a project', 'develop a project', 'make an app', 'create a website', 'build an app', 'college project'],
     'Turn the project idea into a working deliverable through scope definition, implementation, testing, and demonstration.', [
        ('Define the problem and users', 'Write the problem statement, target users, expected outcome, and 3 measurable success criteria.', 'High'),
        ('Select the minimum features', 'Separate must-have features from optional features. Choose tools that fit your current skills and deadline.', 'High'),
        ('Set up and build the core', 'Create the project structure, environment, sample data, and the smallest working end-to-end feature.', 'High'),
        ('Test realistic scenarios', 'Test normal, invalid, and edge-case inputs. Fix errors and note known limitations.', 'Medium'),
        ('Prepare the demonstration', 'Write setup instructions, capture screenshots, prepare a short demo, and document your individual contribution.', 'Medium')]),
    ('time_management', 'Productivity', ['manage my time', 'time management', 'too many tasks', 'procrastinate', 'procrastination', 'organize my day'],
     'Make your workload manageable by prioritizing, scheduling, and reviewing a small number of important tasks.', [
        ('Capture every commitment', 'Write down tasks, deadlines, classes, and personal commitments in one place.', 'High'),
        ('Prioritize by impact and deadline', 'Choose the three most important tasks. Separate urgent work from work that can wait.', 'High'),
        ('Break work into small actions', 'Convert each priority into a first action that can be completed in 20–45 minutes.', 'High'),
        ('Schedule focused sessions', 'Put focus blocks and breaks on your calendar. Keep your phone and unrelated tabs away during each block.', 'Medium'),
        ('Review and adjust daily', 'Record what was completed, identify why tasks slipped, and plan a realistic next day.', 'Medium')]),
    ('budget', 'Personal Finance', ['budget', 'save money', 'saving', 'expenses', 'monthly spending', 'manage money'],
     'Build a realistic spending plan using actual income and expenses, then review it regularly.', [
        ('Record income and spending', 'Collect recent transactions and group expenses into essential, flexible, and occasional categories.', 'High'),
        ('Find spending patterns', 'Calculate category totals and identify recurring costs or avoidable spending.', 'High'),
        ('Set a realistic monthly budget', 'Set limits based on actual income and essential needs. Do not assume money is available if it is not.', 'High'),
        ('Choose a savings target', 'Set a modest, achievable target after essential expenses and obligations are covered.', 'Medium'),
        ('Review weekly', 'Compare planned and actual spending and adjust the next week without ignoring essential needs.', 'Medium')]),
]

DEFAULT_PLANS = {
 'Education': ('Break the subject into learning outcomes, practise actively, and review weak areas.', [('Define the learning target','Write the subject, deadline, and topics you need to understand.','High'),('Check your current level','Try a short quiz and list the concepts you find difficult.','High'),('Create a learning schedule','Divide the topics into manageable daily sessions.','High'),('Practise and explain','Solve exercises and explain each concept in your own words.','Medium'),('Review your progress','Retest yourself and adjust the schedule based on mistakes.','Medium')], ['Use flashcards','Study with a peer']),
 'Career': ('Clarify the role you want, compare its requirements with your current abilities, and build evidence.', [('Choose a specific target','Name the role and collect examples of its entry requirements.','High'),('Assess your current position','List what you can already demonstrate and what is missing.','High'),('Practise the highest-value gap','Choose one skill gap and complete structured practice.','High'),('Create evidence','Make a small portfolio artifact that demonstrates the skill.','Medium'),('Review your next move','Get feedback and decide whether to practise, improve your portfolio, or apply.','Medium')], ['Ask a mentor for feedback','Explore a related role']),
 'Productivity': ('Prioritize the work that matters most, schedule it, and review progress.', [('Capture your tasks','Write down current commitments and deadlines.','High'),('Select priorities','Choose the three tasks with the greatest impact.','High'),('Break down the work','Turn each task into small actions.','High'),('Schedule focus time','Reserve time and reduce distractions.','Medium'),('Review the day','Track completion and adjust tomorrow’s plan.','Medium')], ['Use a paper checklist','Try timed focus sessions']),
 'Projects': ('Define a manageable scope, build a working version, test it, and document the result.', [('Define the problem','Describe the user, problem, and expected outcome.','High'),('Plan the minimum version','List essential features and tools.','High'),('Prepare the environment','Set up files, dependencies, and sample data.','High'),('Build the core feature','Implement the most important working feature.','High'),('Test and document','Test cases and prepare setup and demo instructions.','Medium')], ['Reduce optional features','Build a prototype first']),
 'Personal Finance': ('Understand spending, set realistic limits, and review your budget.', [('Record income and expenses','List monthly income and essential and optional expenses.','High'),('Set spending limits','Set realistic limits based on actual needs.','High'),('Identify adjustments','Find flexible costs that can be reduced.','Medium'),('Set a savings target','Choose a manageable target after essential expenses.','Medium'),('Review weekly','Compare actual spending with the plan.','Medium')], ['Use a spreadsheet','Review recurring subscriptions'])}

class SmartGuideAgent:
    def __init__(self, model_path, csv_path):
        self.model = None
        try:
            import joblib
            if Path(model_path).exists():
                self.model = joblib.load(model_path)
        except Exception:
            pass
        self.examples = []
        if Path(csv_path).exists():
            with open(csv_path, newline='', encoding='utf-8') as f:
                self.examples = list(csv.DictReader(f))

    def classify(self, text):
        if self.model:
            try:
                return str(self.model.predict([text])[0])
            except Exception:
                pass
        scores = {c: sum(1 for term in terms if term in text.lower()) for c, terms in KEYWORDS.items()}
        return max(scores, key=scores.get) if max(scores.values()) else 'Productivity'

    def detect_intent(self, text):
        q = ' '.join(text.lower().replace('-', ' ').split())
        # Specific intents are checked before broad category classification.
        for name, category, phrases, recommendation, steps in INTENTS:
            if any(phrase in q for phrase in phrases):
                return name, category, recommendation, steps
        return None

    def create_plan(self, problem, goal, days):
        intent = self.detect_intent(problem)
        if intent:
            intent_name, category, recommendation, raw_steps = intent
        else:
            category = self.classify(problem)
            recommendation, raw_steps, _ = DEFAULT_PLANS.get(category, DEFAULT_PLANS['Productivity'])
            intent_name = 'general_' + category.lower().replace(' ', '_')

        count = len(raw_steps)
        days = max(1, int(days))
        steps = []
        for i, item in enumerate(raw_steps):
            start = min(days, round(i * days / count) + 1)
            end = min(days, max(start, round((i + 1) * days / count)))
            steps.append({'title': item[0], 'detail': item[1], 'priority': item[2],
                          'duration': f'Day {start}' if start == end else f'Days {start}-{end}'})
        return {'category': category, 'intent': intent_name, 'recommendation': recommendation,
                'steps': steps, 'alternatives': [], 'goal': goal or 'Make steady progress and review the outcome.'}

    def follow_up(self, question, category):
        q = question.lower()
        if any(x in q for x in ['first', 'start', 'begin']):
            return 'Start with the first step and produce its stated output before moving on.'
        if any(x in q for x in ['time', 'late', 'deadline']):
            return 'Keep the high-priority actions, reduce optional work, and split each remaining action into short sessions.'
        if any(x in q for x in ['difficult', 'stuck', 'problem']):
            return 'Identify the exact point of difficulty, try the smallest test that can reveal the cause, and adjust that part before continuing.'
        return f'For this {category.lower()} goal, use the next unfinished action and check whether its output moves you closer to the result you described.'
