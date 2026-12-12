# College FAQ Chatbot (RAG)

A chatbot that answers questions about a college using only the information in a CSV dataset. If the answer isn't in the dataset, it says so instead of guessing.

I built this as a Retrieval-Augmented Generation (RAG) project. The idea is simple: instead of letting a language model answer from its own memory, the app first searches the dataset for the most relevant records and then asks the model to write an answer using only those records.

## How it works

1. The CSV is loaded and cleaned (empty rows and duplicates are removed).
2. Each row is turned into one searchable text: `Question: ... Answer: ...`.
3. Every text is converted into an embedding with Sentence Transformers and stored in a FAISS index. The index is saved to disk so it is only built once.
4. When a user asks something, the question is embedded with the same model and the 3 closest records are retrieved.
5. Records with a similarity score below the threshold (0.35) are thrown away. If nothing is left, the bot replies with the fallback message without calling the LLM at all.
6. Otherwise the remaining records and the question are sent to the LLM (via Groq), which is told to answer only from that context.

If the information isn't available, the bot replies:

> I could not find this information in the provided dataset.

## Features

- Dataset loading and cleaning with Pandas
- Semantic search using Sentence Transformers (`all-MiniLM-L6-v2`) and FAISS
- Similarity threshold to reject unrelated questions
- Answers generated from retrieved records only
- Streamlit chat interface with:
  - chat input and user/bot messages
  - conversation history in the sidebar
  - clear chat button
  - loading spinner while the answer is generated
  - error messages if retrieval or the API call fails
  - retrieved source records with similarity scores
- A Test Report page inside the app that runs all test cases

## Tech stack

- Python
- Pandas
- Sentence Transformers
- FAISS
- Groq API (`openai/gpt-oss-20b`)
- Streamlit

## Project structure

```
rag-dataset-chatbot/
├── data/
│   └── college_faq.csv
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── llm.py
│   ├── chatbot.py
│   └── evaluation.py
├── screenshots/
├── app.py
├── run_tests.py
├── test_retrieval.py
├── requirements.txt
├── .env.example
├── README.md
└── test_report.md
```

## Dataset

The dataset is a small College FAQ file I created for this project (`data/college_faq.csv`). It has three columns: Category, Question and Answer, and covers courses, admissions, fees, hostel, placements, facilities and contact details.

It deliberately contains one blank row and one duplicate row so the cleaning step has something to remove. After cleaning, 29 rows become 27.

## Installation

You need Python 3.10 or later.

```bash
git clone <your-repository-url>
cd rag-dataset-chatbot
python -m venv venv
```

Activate the virtual environment:

```bash
# Windows (Git Bash)
source venv/Scripts/activate

# Windows (Command Prompt)
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

Then install the dependencies:

```bash
pip install -r requirements.txt
```

## Environment variables

The app needs a Groq API key. You can get a free one at https://console.groq.com.

Copy the example file:

```bash
cp .env.example .env
```

Open `.env` and fill in your details:

```
GROQ_API_KEY=your_key_here
GROQ_MODEL=openai/gpt-oss-20b
```

The `.env` file is listed in `.gitignore`, so your key is never uploaded. Please don't commit it.

If Groq reports that the model doesn't exist, run the snippet below to see which models your key can use, and put one of them in `GROQ_MODEL`.

```bash
python -c "from dotenv import load_dotenv; load_dotenv(); from groq import Groq; [print(m.id) for m in Groq().models.list().data]"
```

## Running the app

```bash
streamlit run app.py
```

The first run downloads the embedding model (about 90 MB) and builds the `index/` folder, so it takes a minute. After that it starts quickly. If you edit the CSV, delete the `index/` folder so the embeddings are rebuilt.

## Sample questions

| Question | What should happen |
|---|---|
| What courses are available? | Lists B.Tech, M.Tech, MBA and MCA |
| What is the B.Tech tuition fee? | Rs. 85,000 per year |
| What is the admission eligibility for Computer Science? | 60% marks in Physics, Chemistry and Mathematics, plus an entrance exam score |
| Which programs can students study? | Same course list, even though the wording is different |
| Does the institution help students find jobs? | Placement information |
| What is the hostel fee? | Fallback message, because the dataset has no hostel fee |
| What scholarships are available? | Fallback message |
| What is the weather today? | Fallback message |

## Testing

There are 14 test cases in three groups:

- **Factual:** answers that are clearly in the dataset
- **Paraphrased:** the same question asked in different words
- **Out-of-dataset:** questions the dataset can't answer, where the bot must use the fallback message

Each test is also checked for two things:

- **Retrieval:** was the correct dataset record among the retrieved results?
- **Grounding:** is the answer supported by the retrieved records (or, for out-of-dataset questions, did the bot correctly refuse)?

To run the tests:

```bash
python run_tests.py
```

This prints a pass/fail line for each test and writes the full table to `test_report.md`. You can also open the **Test Report** page in the app's sidebar and click **Run all tests**.

To check only the search step, without the LLM:

```bash
python test_retrieval.py
```

The results are saved in `test_report.md` and `retrieval_report.md`.

## Retrieval settings

- **Top-k:** 3 records per question
- **Similarity threshold:** 0.35. Records scoring below this are treated as not relevant. A lower value lets more paraphrased questions through but risks letting unrelated ones in; a higher value does the opposite.

## Screenshots

Home page

[Home page](screenshots/01_home_page.png)

A question answered from the dataset

[Answered question](screenshots/02_answered_question.png)

A paraphrased question

[Paraphrased question](screenshots/03_paraphrased_question.png)

A question the dataset can't answer (fallback)

[Fallback response](screenshots/04_fallback_response.png)

Retrieved sources with similarity scores

[Retrieved sources](screenshots/06_retrieved_sources.png)

Conversation history

[Conversation history](screenshots/07_conversation_history.png)

Test report

[Test report](screenshots/09_test_report.png)