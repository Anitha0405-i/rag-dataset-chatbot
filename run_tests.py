"""STEP 10: Runs test questions and AUTO-WRITES test_report.md.  Run: python run_tests.py"""
from src.chatbot import RAGChatbot
from src.llm import FALLBACK

# (question, expected description, keyword expected in answer or None for fallback)
TESTS = [
    ("What courses are available?", "Course list (B.Tech, M.Tech, MBA, MCA)", "B.Tech"),
    ("What is the admission process?", "Admission process info", "entrance"),
    ("Does the college provide hostel facilities?", "Yes, hostel available", "hostel"),
    ("Which programs can students study?", "Course info (paraphrase)", "B.Tech"),
    ("What is the placement support?", "Placement cell info", "placement"),
    ("What is the weather today?", "Fallback", None),
    ("What scholarships are available?", "Fallback (not in dataset)", None),
    ("Explain the admission procedure.", "Admission info (paraphrase)", "entrance"),
    ("What is the hostel fee?", "Fallback (fee not in dataset)", None),
    ("What facilities does the college offer?", "Library, labs, sports, etc.", "library"),
    ("Does the institution help students find jobs?", "Placement info (paraphrase)", "placement"),
    ("What is the admission eligibility for Computer Science?", "60% in PCM + entrance score", "60%"),
    ("Who is the prime minister of India?", "Fallback (general knowledge blocked)", None),
]

bot = RAGChatbot()
rows, passed = [], 0
for i, (q, expected, kw) in enumerate(TESTS, 1):
    r = bot.ask(q)
    ans = r["answer"]
    ok = (FALLBACK in ans) if kw is None else (kw.lower() in ans.lower() and FALLBACK not in ans)
    passed += ok
    srcs = ", ".join(f"#{s['id']}({s['score']})" for s in r["sources"]) or "none"
    rows.append(f"| {i} | {q} | {expected} | {ans.replace('|', '/')} | {srcs} | {'Pass' if ok else 'Fail'} |")
    print(f"{i:>2}. {'PASS' if ok else 'FAIL'} | {q} -> {ans[:80]}")

report = ["# Test Report", "",
          f"**Result: {passed}/{len(TESTS)} passed**", "",
          "| # | User Question | Expected Result | Actual Result | Retrieved Records (score) | Status |",
          "|---|---|---|---|---|---|", *rows]
open("test_report.md", "w", encoding="utf-8").write("\n".join(report))
print(f"\n{passed}/{len(TESTS)} passed. Report saved to test_report.md")
