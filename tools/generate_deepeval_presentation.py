from pptx import Presentation

prs = Presentation()
slides = [
    ("DeepEval: Evaluating LLM Interview Evaluators", "Overview of metrics and process"),
    ("Core Metrics", "G-Eval, Correctness, Consistency, Bias, Calibration, Inter-rater Reliability"),
    ("Golden Dataset", "Expert-labeled Q/A per role; versioned and expanded over time"),
    ("Workflow", "Collect -> Annotate -> Test -> Improve -> Re-run")
]

for title, body in slides:
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    slide.placeholders[1].text = body

prs.save(r"c:\Users\LENOVO\test_smartcv\docs\deepeval_overview.pptx")
print("Saved presentation.")