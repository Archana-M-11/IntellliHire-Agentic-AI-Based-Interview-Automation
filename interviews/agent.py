
import json
import re
import traceback
from typing import TypedDict

from django.conf import settings
from django.utils import timezone
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from .models import InterviewSession, Question


# ── Question banks (fallbacks + skip transitions) ─────────────────────────────

PERSONAL_QUESTIONS = [
    # "introduce yourself" is asked in greeting — NOT listed here
    "What are your key strengths?",
    "What is your biggest weakness and how are you working on it?",
    "Where do you see yourself in 5 years?",
    "What are your hobbies and interests outside of work?",
    "Why did you choose this field or career?",
    "How do you handle stress and pressure?",
    "Describe a situation where you showed leadership.",
    "What motivates you to do your best work?",
    "Why are you interested in this opportunity?",
    "How do you handle conflicts or disagreements in a team?",
]

RESUME_QUESTIONS = [
    "Can you walk me through your educational background?",
    "Tell me about your most significant project and your role in it.",
    "What technologies or tools have you worked with most?",
    "Describe any internship or work experience you have had.",
    "What was the biggest challenge in one of your projects and how did you solve it?",
    "Which subject or course did you enjoy the most and why?",
    "Do you have any certifications or online courses relevant to this role?",
    "Tell me about a time you worked in a team — what was your contribution?",
    "What is the most complex technical problem you have solved so far?",
    "Is there anything on your resume you would like to highlight?",
]

TECHNICAL_QUESTIONS = [
    "What programming languages are you most comfortable with?",
    "Can you explain the difference between object-oriented and functional programming?",
    "How would you approach debugging a complex issue in production?",
    "What is your understanding of data structures like arrays, linked lists, and trees?",
    "Can you explain what REST APIs are and how they work?",
    "How do you ensure the quality and reliability of your code?",
    "What is the difference between SQL and NoSQL databases?",
    "Can you explain version control and how you use Git?",
    "How would you design a simple web application from scratch?",
    "What software development best practices do you follow?",
]

STAGE_ORDER = ['personal', 'resume', 'technical']
QUESTIONS_PER_STAGE = 10

# Keywords that mean "skip to next stage"
SKIP_KEYWORDS = [
    'move to next', 'next round', 'next stage', 'skip', 'move on',
    'go to resume', 'go to technical', 'resume round', 'technical round',
    'move to resume', 'move to technical', 'next section', 'proceed',
]


CATEGORY_MAP = {'personal': 'PERSONAL', 'resume': 'RESUME', 'technical': 'TECHNICAL'}
STAGE_LABELS = {'personal': 'Personal', 'resume': 'Resume', 'technical': 'Technical'}
INTRO_QUESTION = "Can you introduce yourself?"
NO_EVAL = {'score': 0, 'feedback': '', 'needs_elaboration': False, 'is_vague': False}

# Keys that are saved to session.agent_state between turns
PERSISTED_KEYS = [
    'current_stage',
    'stage_question_count',
    'questions_asked_texts',
    'has_pending_question',
    'pending_question_text',
    'pending_question_category',
]


class InterviewState(TypedDict, total=False):
    # ---- persisted between turns (same key names as the old agent_state) ----
    current_stage: str
    stage_question_count: dict
    questions_asked_texts: list
    has_pending_question: bool
    pending_question_text: str
    pending_question_category: str
    # ---- per-turn (thrown away after the graph finishes) ----
    candidate_message: str
    is_greeting: bool
    wants_skip: bool
    transition_prefix: str
    reply: dict


class InterviewAgent:

    def __init__(self, session: InterviewSession):
        self.session = session
        self.api_key = settings.GEMINI_API_KEY
        self.model = getattr(settings, 'GEMINI_MODEL', 'gemini-3.5-flash')

        if not self.session.agent_state:
            self.session.agent_state = self._default_state()
            self.session.save()

        self.graph = self._build_graph()

    # =========================================================================
    # GRAPH DEFINITION
    # =========================================================================

    def _build_graph(self):
        g = StateGraph(InterviewState)

        g.add_node('detect_intent', self.node_detect_intent)
        g.add_node('greet', self.node_greet)
        g.add_node('score_answer', self.node_score_answer)
        g.add_node('advance_stage', self.node_advance_stage)
        g.add_node('ask_question', self.node_ask_question)
        g.add_node('conclude', self.node_conclude)

        g.add_edge(START, 'detect_intent')
        g.add_conditional_edges(
            'detect_intent', self.route_entry,
            {'greet': 'greet', 'score_answer': 'score_answer'},
        )
        g.add_conditional_edges(
            'score_answer', self.route_after_score,
            {'ask_question': 'ask_question', 'advance_stage': 'advance_stage', 'conclude': 'conclude'},
        )
        g.add_edge('advance_stage', 'ask_question')
        g.add_edge('greet', END)
        g.add_edge('ask_question', END)
        g.add_edge('conclude', END)

        return g.compile()

    def graph_mermaid(self) -> str:
        """Mermaid diagram of the graph - paste into README / mermaid.live for your portfolio."""
        return self.graph.get_graph().draw_mermaid()

    # =========================================================================
    # NODES  (each returns only the state keys it changes)
    # =========================================================================

    def node_detect_intent(self, state: InterviewState):
        """Is this the greeting turn, a normal answer, or a 'skip to next stage' request?"""
        if state.get('is_greeting'):
            return {'wants_skip': False}
        msg = state.get('candidate_message', '').lower().strip()
        return {'wants_skip': any(kw in msg for kw in SKIP_KEYWORDS)}

    def node_greet(self, state: InterviewState):
        name = self.session.candidate_name
        text = ''
        try:
            text = self._call_llm(
                system="You are a friendly HR interviewer. Reply with plain text only.",
                history=self._history(),
                max_tokens=500, timeout=30,
            ).strip()
        except Exception as e:
            print(f"[Agent] Greeting call failed: {e}")

        if not text:
            text = (
                f"Hello {name}, welcome! Today's interview has three stages: Personal, Resume, and Technical. "
                f"{INTRO_QUESTION}"
            )

        return {
            'current_stage': 'personal',
            'has_pending_question': True,
            'pending_question_text': INTRO_QUESTION,
            'pending_question_category': 'PERSONAL',
            'reply': {
                'message': text,
                'stage': 'personal',
                'action': 'ask_question',
                'question_category': 'PERSONAL',
                'evaluation': NO_EVAL,
            },
        }

    def node_score_answer(self, state: InterviewState):
        """Score the answer to the pending question (separate, dedicated LLM call) and save it."""
        if not state.get('has_pending_question') or not state.get('pending_question_text', '').strip():
            return {}

        question = state['pending_question_text']
        category = state.get('pending_question_category', 'PERSONAL')
        answer = state['candidate_message']

        if state.get('wants_skip'):
            # Skipped questions stay unscored so they don't distort the average.
            self._save_question_answer(
                question, category, "[Candidate requested to move to next stage]",
                None, "Candidate skipped to next stage",
            )
        else:
            result = self._score_answer(question, answer)
            self._save_question_answer(question, category, answer, result['score'], result['feedback'])

        return {'has_pending_question': False}

    def node_advance_stage(self, state: InterviewState):
        next_stage = self._next_stage(state['current_stage'])
        if state.get('wants_skip'):
            prefix = f"Sure! Moving to the {STAGE_LABELS[next_stage]} stage now. "
        else:
            prefix = f"Thanks, that wraps up the {STAGE_LABELS.get(state['current_stage'], 'previous')} round. Let's move to the {STAGE_LABELS[next_stage]} round. "
        self.session.current_stage = next_stage
        return {'current_stage': next_stage, 'transition_prefix': prefix}

    def node_ask_question(self, state: InterviewState):
        stage = state['current_stage']
        asked = list(state.get('questions_asked_texts', []))

        question = self._generate_question(state)
        message = state.get('transition_prefix', '') + question

        counts = dict(state.get('stage_question_count', {'personal': 0, 'resume': 0, 'technical': 0}))
        counts[stage] = counts.get(stage, 0) + 1
        asked.append(question)

        return {
            'stage_question_count': counts,
            'questions_asked_texts': asked[-40:],
            'has_pending_question': True,
            'pending_question_text': question,
            'pending_question_category': CATEGORY_MAP.get(stage, 'PERSONAL'),
            'reply': {
                'message': message,
                'stage': stage,
                'action': 'ask_question',
                'question_category': CATEGORY_MAP.get(stage, 'PERSONAL'),
                'evaluation': NO_EVAL,
            },
        }

    def node_conclude(self, state: InterviewState):
        self.generate_final_evaluation()
        self.session.complete_interview()
        return {
            'has_pending_question': False,
            'pending_question_text': '',
            'reply': {
                'message': (
                    f"Thank you {self.session.candidate_name}! The interview is now complete. "
                    "Our team will review your responses and get back to you soon."
                ),
                'stage': 'close',
                'action': 'conclude',
                'question_category': 'PERSONAL',
                'evaluation': NO_EVAL,
            },
        }

    # =========================================================================
    # ROUTERS  (plain Python decides the flow - NOT the LLM)
    # =========================================================================

    def route_entry(self, state: InterviewState) -> str:
        return 'greet' if state.get('is_greeting') else 'score_answer'

    def route_after_score(self, state: InterviewState) -> str:
        stage = state['current_stage']
        quota_done = state.get('stage_question_count', {}).get(stage, 0) >= QUESTIONS_PER_STAGE

        if state.get('wants_skip') or quota_done:
            return 'advance_stage' if self._next_stage(stage) else 'conclude'
        return 'ask_question'

    # =========================================================================
    # PUBLIC API (same as old agent)
    # =========================================================================

    def start_interview(self):
        self.session.start_interview()
        self.session.agent_state = self._default_state()
        self.session.conversation_history = [{
            'role': 'user',
            'content': (
                f"Start the interview for {self.session.candidate_name}. "
                "Greet them by name warmly. "
                "Say in ONE short sentence the 3 stages are Personal, Resume, and Technical. "
                "No explanation of each stage. Then ask: Can you introduce yourself?"
            ),
            'timestamp': timezone.now().isoformat(),
        }]
        self.session.save()
        return self.process_message('__GREETING__')

    def process_message(self, candidate_message: str):
        is_greeting = candidate_message.startswith('__GREETING__')
        saved = self.session.agent_state or self._default_state()

        if not is_greeting:
            self.session.conversation_history.append({
                'role': 'user',
                'content': candidate_message,
                'timestamp': timezone.now().isoformat(),
            })
        self.session.conversation_history = self.session.conversation_history[-30:]

        graph_input = {k: saved[k] for k in PERSISTED_KEYS if k in saved}
        graph_input.update({'candidate_message': candidate_message, 'is_greeting': is_greeting})

        try:
            result = self.graph.invoke(graph_input)
        except Exception as e:
            print(f"[Agent] Graph run failed: {e}")
            traceback.print_exc()
            return self._safe_fallback(saved)

        reply = result['reply']
        self.session.conversation_history.append({
            'role': 'assistant',
            'content': reply['message'],
            'timestamp': timezone.now().isoformat(),
        })
        self.session.agent_state = {k: result[k] for k in PERSISTED_KEYS if k in result}
        self.session.current_stage = result.get('current_stage', self.session.current_stage)
        self.session.save()
        return reply

    # =========================================================================
    # HELPERS
    # =========================================================================

    def _default_state(self):
        return {
            'current_stage': 'greeting',
            'stage_question_count': {'personal': 0, 'resume': 0, 'technical': 0},
            # greeting question pre-marked as asked so it is never repeated
            'questions_asked_texts': [
                "Can you introduce yourself briefly?",
                "Can you introduce yourself?",
                "introduce yourself",
            ],
            'has_pending_question': False,
            'pending_question_text': '',
            'pending_question_category': 'PERSONAL',
        }

    @staticmethod
    def _next_stage(stage: str):
        """Next stage name, or None if `stage` is the last one."""
        if stage not in STAGE_ORDER:           # e.g. old sessions still in 'greeting'
            return STAGE_ORDER[0]
        idx = STAGE_ORDER.index(stage)
        return STAGE_ORDER[idx + 1] if idx + 1 < len(STAGE_ORDER) else None

    def _history(self):
        return [
            m for m in self.session.conversation_history[-14:]
            if m.get('role') in ('user', 'assistant') and m.get('content')
        ]

    def _bank_question(self, stage: str, asked) -> str:
        bank = {
            'personal': PERSONAL_QUESTIONS,
            'resume': RESUME_QUESTIONS,
            'technical': TECHNICAL_QUESTIONS,
        }.get(stage, PERSONAL_QUESTIONS)
        asked = set(asked)
        return next((q for q in bank if q not in asked), f"Tell me more about your {stage} experience.")

    # ---- LLM plumbing (LangChain chat models; swap provider in one place) -----

    def _llm(self, max_tokens, timeout):
        # Gemini 3.x: keep Google's default sampling settings (they recommend not changing them).
        # thinking_level="low" keeps replies fast for a live interview.
        # max_output_tokens is generous because thinking tokens count toward it.
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=self.model,
            google_api_key=self.api_key,
            max_output_tokens=max_tokens,
            timeout=timeout,
            max_retries=1,
            thinking_level="low",
        )

    def _call_llm(self, system, history=None, user=None, max_tokens=500, timeout=30) -> str:
        messages = [SystemMessage(content=system)]
        for m in history or []:
            cls = HumanMessage if m['role'] == 'user' else AIMessage
            messages.append(cls(content=m['content']))
        if user:
            messages.append(HumanMessage(content=user))
        # .text joins text blocks (Gemini 3 can return a list of content blocks)
        return self._llm(max_tokens, timeout).invoke(messages).text

    # ---- Question generation --------------------------------------------------

    def _generate_question(self, state: InterviewState) -> str:
        asked = state.get('questions_asked_texts', [])
        stage = state['current_stage']
        try:
            raw = self._call_llm(
                system=self._question_system_prompt(state),
                history=self._history(),
                max_tokens=600, timeout=30,
            )
            q = self._clean_question(raw)
            norm = lambda s: re.sub(r'\W+', ' ', s.lower()).strip()
            if q and len(q) < 400 and norm(q) not in {norm(a) for a in asked}:
                return q
            print("[Agent] LLM question empty/duplicate -> using bank")
        except Exception as e:
            print(f"[Agent] Question call failed: {e}")
        return self._bank_question(stage, asked)

    def _question_system_prompt(self, state: InterviewState) -> str:
        stage = state['current_stage']
        counts = state.get('stage_question_count', {})
        asked_list = "\n".join(f"- {q}" for q in state.get('questions_asked_texts', [])[-20:]) or "None"

        resume_context = ""
        parsed = self.session.parsed_resume_data or {}
        if parsed.get('skills'):
            resume_context += f"Candidate skills: {', '.join(parsed['skills'][:6])}\n"
        if stage == 'resume' and parsed.get('key_projects'):
            resume_context += f"Candidate projects: {', '.join(parsed['key_projects'][:3])}\n"

        return f"""You are an HR interviewer. Ask the next interview question.

Candidate: {self.session.candidate_name}
Stage: {stage} ({counts.get(stage, 0)}/{QUESTIONS_PER_STAGE} done)
{resume_context}
Stage question types:
- personal: strengths, weaknesses, goals, hobbies, motivation, stress, leadership
- resume: education, projects, experience, tools, certifications, teamwork
- technical: programming, debugging, data structures, APIs, databases, design

DO NOT repeat these already-asked questions:
{asked_list}

Reply with ONLY the single question text. No quotes, no numbering, no extra commentary."""

    def _clean_question(self, raw: str) -> str:
        text = (raw or '').strip()
        if text.startswith('{'):                       # model replied in JSON anyway
            parsed = self._extract_json(text)
            text = str(parsed.get('message', '')).strip()
        return text.strip('"\' \n')

    # ---- Scoring --------------------------------------------------------------

    def _score_answer(self, question: str, answer: str) -> dict:
        prompt = (
            f"Score this interview answer 1-10.\n\n"
            f"Question: {question}\nAnswer: {answer}\n\n"
            'Reply ONLY with JSON: {"score": 7, "feedback": "One specific sentence about this answer."}'
        )
        try:
            content = self._call_llm(
                system="You are a strict but fair interview evaluator.",
                user=prompt, max_tokens=400, timeout=20,
            )
            parsed = self._extract_json(content)
            if parsed and 'score' in parsed:
                score = max(1, min(10, int(float(parsed['score']))))
                return {'score': score, 'feedback': parsed.get('feedback', '')}
        except Exception as e:
            print(f"[Agent] Scoring call failed: {e}")
        return self._estimate_score(answer)

    @staticmethod
    def _estimate_score(answer: str) -> dict:
        words = len(answer.split())
        if words < 5:
            return {'score': 3, 'feedback': 'Answer was very brief. More detail needed.'}
        if words < 15:
            return {'score': 5, 'feedback': 'Adequate but could be more detailed.'}
        if words < 40:
            return {'score': 7, 'feedback': 'Good answer with reasonable detail.'}
        return {'score': 8, 'feedback': 'Detailed and well-explained answer.'}

    def _extract_json(self, text: str) -> dict:
        text = (text or '').strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        match = re.search(r'\{[\s\S]*?\}', text)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        return {}

    # ---- Persistence ------------------------------------------------------------

    def _save_question_answer(self, question_text, category, answer_text, score, feedback):
        try:
            final_score = None
            if score is not None:
                try:
                    final_score = max(1.0, min(10.0, float(score)))
                except (ValueError, TypeError):
                    final_score = 5.0
            Question.objects.create(
                session=self.session,
                question_text=question_text,
                category=category,
                answer_text=answer_text,
                answer_received_at=timezone.now(),
                score=final_score,
                feedback=feedback,
                was_vague=False,
                follow_up_count=0,
            )
        except Exception as e:
            print(f"[Agent] ERROR saving Q&A: {e}")
            traceback.print_exc()

    def _safe_fallback(self, saved):
        """Last-resort reply if the whole graph crashes - interview keeps going from the bank."""
        stage = saved.get('current_stage', 'personal')
        stage = stage if stage in STAGE_ORDER else 'personal'
        q = self._bank_question(stage, saved.get('questions_asked_texts', []))
        return {
            'message': q, 'stage': stage, 'action': 'ask_question',
            'question_category': CATEGORY_MAP[stage], 'evaluation': NO_EVAL,
        }

    # =========================================================================
    # FINAL EVALUATION  (called from the `conclude` node, and by anti-cheat termination)
    # =========================================================================

    def generate_final_evaluation(self):
        questions = list(Question.objects.filter(session=self.session))
        scored = [q for q in questions if q.score is not None]
        avg = round(sum(q.score for q in scored) / len(scored), 2) if scored else 0.0

        tech_qs = [q for q in scored if q.category in ('TECHNICAL', 'CODING')]
        comm_qs = [q for q in scored if q.category in ('PERSONAL', 'BEHAVIORAL', 'RESUME')]
        tech = round(sum(q.score for q in tech_qs) / len(tech_qs), 2) if tech_qs else None
        comm = round(sum(q.score for q in comm_qs) / len(comm_qs), 2) if comm_qs else None

        qa_summary = ""
        for i, q in enumerate(questions[:20], 1):
            score_str = f"{q.score:.1f}/10" if q.score is not None else "unscored"
            qa_summary += (
                f"Q{i} [{q.category}]: {q.question_text[:100]}\n"
                f"Answer: {q.answer_text[:150]}\nScore: {score_str}\n\n"
            )

        prompt = f"""Write a professional interview evaluation report for {self.session.candidate_name}.

Data: {len(questions)} questions, {len(scored)} scored, average {avg}/10, {self.session.cheating_score} violations.

Q&A:
{qa_summary}

Required sections:
1. Overall Summary (2-3 sentences based on actual answers)
2. Technical Rating: X/10
3. Communication Rating: X/10
4. Top 3 Strengths (specific to this candidate)
5. Top 3 Areas for Improvement
6. Hiring Recommendation: Yes / Maybe / No - one sentence reason"""

        try:
            report = self._call_llm(
                system="You are a professional HR evaluator. Be specific and concise.",
                user=prompt, max_tokens=2500, timeout=60,
            )
        except Exception as e:
            print(f"[Agent] Final eval error: {e}")
            report = (
                f"Evaluation Report for {self.session.candidate_name}\n\n"
                f"1. Overall Summary: Completed with average score {avg}/10 across {len(scored)} questions.\n"
                f"2. Technical Rating: {f'{tech}/10' if tech else 'N/A'}\n"
                f"3. Communication Rating: {f'{comm}/10' if comm else 'N/A'}\n"
                f"4. Strengths: Participated in all stages.\n"
                f"5. Areas for Improvement: Provide more detailed answers.\n"
                f"6. Hiring Recommendation: Maybe - Manual review recommended."
            )

        self.session.evaluation_report = report
        self.session.score = avg
        if tech is not None:
            self.session.technical_score = tech
        if comm is not None:
            self.session.communication_score = comm
        self.session.save()
        return report