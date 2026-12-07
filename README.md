# IntelliHire – Agentic AI-Based Interview Automation System

An AI-powered interview automation platform that streamlines the recruitment process by conducting structured interviews, evaluating candidate responses, parsing resumes, and generating interview evaluation reports.

## 🚀 Overview

IntelliHire is a web-based interview automation system designed to help organizations conduct and manage candidate interviews efficiently.

The platform uses **LangChain, LangGraph, and Google's Gemini 3.5 Flash** to power an AI-driven interview workflow. It generates contextual interview questions, evaluates candidate answers, manages interview stages, and produces structured evaluation reports.

It also incorporates resume parsing, real-time interview monitoring, and HR dashboards to simplify recruitment management.

## ✨ Key Features

### 1. AI-Powered Interview Agent
- Conducts automated interviews through an AI-driven conversational interface.
- Uses LangGraph to orchestrate the interview workflow.
- Generates dynamic interview questions using Gemini 3.5 Flash.
- Maintains conversation history and interview state across interactions.
- Supports three interview stages:
  - Personal Round
  - Resume-Based Round
  - Technical Round
- Tracks previously asked questions to minimize repetition.
- Supports stage transitions and interview completion.

### 2. Intelligent Resume Parsing
- Supports PDF and DOCX resume uploads.
- Extracts resume text using PyPDF2 and python-docx.
- Uses Gemini 3.5 Flash through LangChain to extract structured candidate information.
- Identifies:
  - Technical and soft skills
  - Work experience
  - Educational background
  - Projects
  - Certifications
  - Years of experience
  - Languages
- Includes a rule-based fallback parser when AI parsing is unavailable.

### 3. AI-Based Answer Evaluation
- Evaluates candidate responses using Gemini.
- Assigns scores on a scale of 1–10.
- Generates feedback for individual answers.
- Maintains question-wise evaluation records.
- Calculates overall, technical, and communication scores.

### 4. Automated Interview Reports
- Generates structured interview evaluation reports.
- Identifies candidate strengths and improvement areas.
- Provides technical and communication ratings.
- Generates a hiring recommendation (Yes / Maybe / No) based on interview responses.

### 5. Anti-Cheating Monitoring
- Tracks interview violations and suspicious activities.
- Records cheating events and associated metadata.
- Maintains a cheating score for each interview.
- Supports automatic interview termination when the configured violation threshold is reached.

### 6. HR and Company Management
- Company registration and login.
- Subscription plan management.
- HR user management.
- Individual and bulk interview creation.
- Automated interview invitation emails.
- Interview progress tracking and evaluation dashboards.
- Excel-based bulk candidate upload.

### 7. Interview Management
- Secure interview links using unique session tokens.
- Resume upload before interview commencement.
- Camera and microphone permission handling.
- Interview video recording upload.
- Interview completion and cancellation notifications.

## 🧠 AI Architecture

IntelliHire uses LangChain for LLM integration and LangGraph for stateful workflow orchestration.

### Technology Flow

```mermaid
flowchart TD
    A[Candidate Starts Interview] --> B[Interview Agent]
    B --> C[LangGraph StateGraph]
    C --> D[Intent Detection]
    D --> E{Interview State}
    E -->|Greeting| F[Greeting Node]
    E -->|Candidate Answer| G[Answer Evaluation Node]
    G --> H{Stage Transition?}
    H -->|Continue| I[Question Generation Node]
    H -->|Next Stage| J[Advance Stage Node]
    J --> I
    H -->|Complete| K[Final Evaluation Node]
    F --> L[Gemini 3.5 Flash]
    I --> L
    G --> L
    K --> L
    L --> M[Interview Response / Evaluation]
    M --> N[(Database)]
```

### LangChain and LangGraph Integration

**LangChain**
- Integrates Google's Gemini 3.5 Flash model.
- Manages system prompts and conversational messages.
- Handles LLM invocations for question generation, answer evaluation, and report generation.

**LangGraph**
- Implements the interview workflow using `StateGraph`.
- Maintains interview state across multiple interactions.
- Organizes interview operations into dedicated nodes.
- Uses conditional edges to control workflow transitions.
- Supports persistent interview progress through Django session data.

### Interview Workflow Nodes

| Node | Responsibility |
|---|---|
| `detect_intent` | Detects greeting and stage-skip requests |
| `greet` | Generates the initial interview greeting |
| `score_answer` | Evaluates and saves candidate answers |
| `advance_stage` | Moves the interview to the next stage |
| `ask_question` | Generates the next interview question |
| `conclude` | Generates the final evaluation and completes the interview |

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Backend | Python, Django |
| REST APIs | Django REST Framework |
| AI / LLM | Google Gemini 3.5 Flash |
| LLM Framework | LangChain |
| Agent Orchestration | LangGraph |
| Resume Processing | PyPDF2, python-docx |
| Database | Django-supported database configuration |
| Frontend | HTML, CSS, JavaScript |
| Bulk Data Processing | OpenPyXL |
| Communication | SMTP Email |
| Version Control | Git, GitHub |

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd IntelliHire
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**
```bash
venv\Scripts\activate
```

**Linux / macOS**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the Django project root.

```env
SECRET_KEY=your-django-secret-key
DEBUG=True

GEMINI_API_KEY=your-gemini-api-key
GEMINI_MODEL=gemini-3.5-flash

EMAIL_HOST_USER=your-email@gmail.com
EMAIL_HOST_PASSWORD=your-gmail-app-password
```

Configure additional database and email settings according to your Django settings.

**Important:** Never commit your actual `.env` file or API credentials to GitHub. Use `.env.example` to share the required configuration.

### 5. Apply Database Migrations

```bash
python manage.py makemigrations
python manage.py migrate
```

### 6. Run the Development Server

```bash
python manage.py runserver
```

Open the application:

```text
http://127.0.0.1:8000/
```

## 📂 Core Project Modules

| Module | Description |
|---|---|
| `agent.py` | LangGraph-based interview workflow and AI orchestration |
| `resume_parser.py` | Resume text extraction and AI-powered information parsing |
| `models.py` | Database models for companies, HR users, interviews, questions and cheating events |
| `views.py` | Django views and REST API endpoints |
| `prompts.py` | AI prompt definitions, where applicable |
| `settings.py` | Application configuration and environment variables |

## 🔐 Security and Configuration

- Environment-based API key management.
- Password hashing for company and HR accounts.
- Unique interview session tokens.
- Resume file type and size validation.
- Interview access and status checks.
- Configurable anti-cheating violation threshold.

## 🎯 Project Objective

The primary objective of IntelliHire is to reduce manual recruitment effort by automating initial candidate interviews, standardizing interview evaluation, and providing HR teams with structured insights for recruitment decisions.

---

**Built with Python, Django, LangChain, LangGraph, and Google Gemini 3.5 Flash.**