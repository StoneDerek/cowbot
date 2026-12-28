# CowBot

CowBot is a chatbot that knows about cows. Ask it about breeds, milk, digestion, diseases, farming or cow tipping, and it answers from Wikipedia articles and links the ones it searched.

Its answers can be wrong. If an animal is sick, call a vet.

This is a changed version of a group project from summer 2025. The topic, the data and most of the code are different now. See [Changes from the original project](#changes-from-the-original-project).

![A recording of the chat page. CowBot answers "How much force would it take to tip over a cow?" and then "Do they sleep standing up?", with links to the articles it searched.](docs/demo.gif)

## Try it

You need Python 3.11 to 3.14 (3.13 at most on an Intel Mac) and a free [Cohere trial key](https://dashboard.cohere.com/api-keys).

```bash
git clone https://github.com/StoneDerek/cowbot.git
cd cowbot
python3 -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
```

```bash
pip install -e .
cp .env.example .env          # then paste your key into .env
cowbot serve                  # then open http://localhost:8000
```

The first start is slow because it downloads a 143 MB safety model and builds a small search index. That index only covers the eight starter articles in `data/sample/`. To search all 70, run `cowbot scrape` and then `cowbot index`.

| Command | What it does |
| --- | --- |
| `cowbot serve` | Starts the chat page on your own computer |
| `cowbot chat` | Runs the same bot in the terminal |
| `cowbot scrape` | Downloads the 70 articles listed in `data/urls.txt`, which takes about 90 seconds |
| `cowbot index` | Rebuilds the search index from the downloaded articles, which takes about 2.5 minutes with a trial key |
| `cowbot eval` | Checks how often the search finds the right article |

To change what CowBot knows about, edit `data/urls.txt` and run both again.

## How it works

```mermaid
flowchart LR
    Q[Question] --> A[Check the question]
    A -->|safe| B[Find 4 passages]
    B --> C[Write an answer]
    C --> D[Check the answer]
    D -->|safe| E[Answer and article links]
    A -->|unsafe| F[Refusal, with 911 and 988 numbers]
    D -->|unsafe| F
```

Articles are split at their headings, embedded with Cohere's `embed-english-v3.0` and stored in Chroma. For each question, the four closest passages go to `command-a-plus-05-2026`, which writes the answer. LangGraph runs the steps in order.

Every question and answer has to pass two safety checks. The first is [KoalaAI/Text-Moderation](https://huggingface.co/KoalaAI/Text-Moderation), a small model that runs on your computer. Long harmless text can hide one bad line from it, so it scores each sentence separately, along with any phrase set apart by quotes, bold or table cells. Then `command-a-plus-05-2026` reads the whole text and judges it. If either check fails or gives an unclear reply, no answer is shown.

The second check also looks for people who may be thinking about suicide or hurting themselves. They get the 988 and 911 numbers first instead of the usual refusal.

The server remembers the last five turns for an hour. The browser cookie only holds a random ID.

## Limits

- It only knows what is in its articles, not all of Wikipedia.
- Answers can be wrong or out of date. Each link shows the date that article was downloaded.
- Follow-up questions are searched exactly as typed, so "What about calves?" may find the wrong article.
- The safety checks have mostly been tested in English. They sometimes block harmless text: the local model wrongly flagged 5 of 349 passages from the articles.
- A trial key allows 1,000 calls a month. Each question uses four, which works out to about 250 questions. It also allows only 20 chat calls a minute, or about six questions.
- It can miss signs that someone is in crisis. It is not a crisis service.
- The server is meant for one person on their own computer. Don't host it publicly as it is.

## Development

```bash
pip install -e ".[dev]"
playwright install chromium
pytest
```

These tests don't need a key or an internet connection. To test against the real models, run `pytest -m live`, which needs a key and uses about 20 calls.

`cowbot eval` asks the 15 questions in `eval/questions.json` and checks that the right article is among the four passages found. On 2026-12-28 it was, for all 15. Most of the questions name their topic, so it's an easy test.

## Changes from the original project

CowBot started in summer 2025 as a group project by high school interns. That version answered academic advising questions from UC Davis web pages. These are the main changes, made in December 2026:

- It answers questions about cows and uses no UC Davis pages.
- The Python code was rewritten as a package you can install, with a terminal chat, tests and a search check.
- The second safety check is a Cohere model instead of Gemma, so Ollama is no longer needed. Command A+ replaced Command R+ for writing answers.

This version isn't affiliated with UC Davis or Wikipedia.

## Credits

Article text is from Wikipedia, under the [CC BY-SA 4.0 license](https://creativecommons.org/licenses/by-sa/4.0/). See [data/sample](data/sample/README.md) for the articles included here. The fonts, scripts and model are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
