# DeepEval — LLM Interview Evaluator

Purpose:
- Validate an LLM that scores candidate interview responses using DeepEval core + secondary metrics.

Golden dataset:
- Human-curated JSON of Q/A with expert_evaluation (technical_score, communication_score, reasoning).
- Version and expand by role & seniority over time.

How to run tests:
1. Activate venv (Windows):
   .venv\Scripts\activate
2. Install deps:
   pip install -r requirements.txt
3. Run tests:
   pytest -q

Growth plan:
- Add 50–100 examples per core role, expand to seniority and behavioral questions.
- Reconcile multiple annotators and version dataset in git.