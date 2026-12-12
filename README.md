# College FAQ Chatbot (RAG)

A chatbot that answers questions about a college using only the information in a CSV dataset. If the answer isn't in the dataset, it says so instead of guessing.

**Live demo:** https://anitha0405-i-rag-dataset-chatbot-app-lqzcug.streamlit.app

I built this as a Retrieval-Augmented Generation (RAG) project. Instead of letting a language model answer from its own memory, the app first searches the dataset for the most relevant records and then asks the model to write an answer using only those records.

## How it works

1. The CSV is loaded and cleaned (empty rows and duplicates are removed).
2. Each row is turned into one searchable text: `Question: ... Answer: ...`.
3. Every text is converted into an embedding with Sentence Transformers and stored in a FAISS index. The index is saved to disk so it is only built once.
4. When a user asks something, the question is embedded with the same model and the 3 closest records are retrieved.
5. Records with a similarity score below the threshold (0.35) are thrown away. If nothing is left, the bot replies with the fallback message without calling the LLM at all.
6. Otherwise the remaining records and the question are sent to the LLM (through Groq), which is told to answer only from that context.

If the information isn't available, the bot replies:

> I could not find this information in the provided dataset.

## Features

- Dataset loading and cleaning with Pandas
- Semantic search using Sentence Transformers (`all-MiniLM-L6-v2`) and FAISS
- Similarity threshold to reject unrelated questions
- Answers generated from the retrieved records only
- Streamlit chat interface with:
  - chat input and user/bot messages
  - conversation history in the sidebar
  - clear chat button
  - loading spinner while the answer is generated
  - error messages if retrieval or the API call fails
  - retrieved source records with similarity scores
- Choice of LLM provider and model (Groq models, or a local Ollama model)
- Upload your own CSV or JSON dataset and chat with it
- Built-in Test Report page that runs all the test cases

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
├── screenshot/
├── app.py
├── run_tests.py
├── requirements.txt
├── GUIDE.md
└── README.md
```

## Dataset

The dataset is a small College FAQ file I created for this project (`data/college_faq.csv`). It has three columns (Category, Question and Answer) and covers courses, admissions, fees, hostel, placements, facilities and contact details.

It deliberately contains one blank row and one duplicate row so the cleaning step has something to remove. After cleaning, 29 rows become 27.

## Installation

You need Python 3.10 or later.

```bash
git clone https://github.com/Anitha0405-i/rag-dataset-chatbot.git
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

Create a file named `.env` in the project folder with:

```
GROQ_API_KEY=your_key_here
GROQ_MODEL=openai/gpt-oss-20b
```

The `.env` file is listed in `.gitignore`, so your key is never uploaded. Please don't commit it.

If you deploy on Streamlit Community Cloud, there is no `.env` file. Put the same two lines in the app's **Settings > Secrets** instead, written like this:

```toml
GROQ_API_KEY = "your_key_here"
GROQ_MODEL = "openai/gpt-oss-20b"
```

If Groq says the model doesn't exist, run the command below to see which models your key can use, and put one of them in `GROQ_MODEL`.

```bash
python -c "from dotenv import load_dotenv; load_dotenv(); from groq import Groq; [print(m.id) for m in Groq().models.list().data]"
```

## Running the app

```bash
streamlit run app.py
```

The first run downloads the embedding model (about 90 MB) and builds the `index/` folder, so it takes a minute. After that it starts quickly. If you edit the CSV, delete the `index/` folder so the embeddings are rebuilt.

The Ollama option only works when you run the app on your own computer with Ollama installed. On the hosted demo, use Groq.

## Sample questions

| Question | What should happen |
|---|---|
| What courses are available? | Lists B.Tech, M.Tech, MBA and MCA |
| What is the B.Tech tuition fee? | Rs. 85,000 per year |
| What is the MBA tuition fee? | Rs. 1,20,000 per year |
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

This prints a pass or fail line for each test and writes the full table to `test_report.md`. You can also open the **Test Report** page in the app's sidebar and click **Run all tests**.

## Retrieval settings

- **Top-k:** 3 records per question
- **Similarity threshold:** 0.35. Records scoring below this are treated as not relevant. A lower value lets more paraphrased questions through but risks letting unrelated ones in. A higher value does the opposite.

## Screenshots

Home page

[Home page](screenshot/Home.png)

Factual question: answered from the dataset

[Factual questions](screenshot/Factual%20questions.png)

Paraphrased question: different words, same meaning

[Paraphrased questions](screenshot/Paraphrased%20questions.png)

Out-of-dataset question: the bot refuses instead of guessing

[Out-of-dataset questions](screenshot/Out-of-dataset%20questions.png)

Retrieval testing: the correct record is found, with its similarity score

[Retrieval testing](screenshot/Retrieval%20testing.png)

Grounding: the answer matches the retrieved source

[Grounding](screenshot/Grounding.png)