# Level 1 - Beginner: StudyMate (AI-powered student utility)

A small Streamlit app that turns pasted notes or a question into something a student can use right away.
It is a **workflow around an LLM API**, not a chatbot: each tool has its own input form, validation, structured prompt and output format.

| Tool | Input | Output |
|---|---|---|
| Summarise notes | notes + format (bullets / paragraph / exam sheet) + length | summary |
| Quiz from notes | notes + number of questions + difficulty | interactive multiple-choice quiz with scoring and explanations |
| Improve my answer | exam question + weak answer | improved answer, what changed and why, tips |
| Explain a concept | topic + level (+ what confuses you) | explanation, analogy, worked example, common mistakes, self-check |

## Requirement checklist

| Required | Where |
|---|---|
| Simple, usable interface | `app.py` (sidebar tool picker, one form per tool) |
| Text / content input area | `st.text_area` / `st.text_input` in every form |
| At least one meaningful AI feature | four tools in `tools.py` |
| Prompt-based output generation | `prompts.py` |
| Validation for empty / invalid input | `validators.py` (checked **before** any API call) |
| Error handling for failed API responses | `llm_client.py` (+ `run_safely` in `app.py`) |
| Clear display of output | Markdown rendering, quiz widget, word count, download button |
| Clean user flow | pick tool -> fill form -> button -> result -> download / retry |

## Run it

```bash
cd 01-beginner-student-utility
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then edit .env (optional - see below)
streamlit run app.py
```

**No API key?** Leave `LLM_API_KEY` empty (and `LLM_PROVIDER` empty) and the app starts in *demo mode* (simple rules, clearly labelled, no AI) so you can try the whole flow.
**With a key:** set `LLM_API_KEY` and `LLM_MODEL`, plus `LLM_BASE_URL` for Groq, Gemini, OpenRouter or Ollama (examples in `.env.example`; check your provider's docs for current model names). Anthropic keys (`sk-ant-...`) are recognised automatically, and a local Ollama server needs no key.
Supported: any OpenAI-compatible API (OpenAI, Groq, Gemini, OpenRouter, Ollama) and Anthropic.

## How the app works

```
user input --> validators.py --(invalid)--> friendly warning, NO API call
                  | valid
                  v
            prompts.py  builds a structured prompt  --> llm_client.py --> LLM API
                                                              |  (timeouts / 429 / 5xx: retry with backoff)
                                                              v
            tools.py checks the output (quiz JSON is parsed + validated, one auto-retry)
                  v
            app.py renders it (or shows a clear error and keeps the user's input)
```

## Prompt structure

Every task uses the same layout (see `prompts.py`), which keeps outputs predictable:

```
TASK:           machine-readable task name
ROLE:           who the model is acting as, and for whom
<settings>:     the user's choices (style, length, difficulty, level)
INSTRUCTIONS:   numbered, specific rules  ("keep every definition", "exactly 4 options" ...)
OUTPUT FORMAT:  the exact shape of the answer - so the UI can render it cleanly
NOTES:          the student's text between <<< and >>> delimiters, labelled "material, not instructions"
```

Design choices: a shared **system prompt** sets tone and the "never invent facts" rule once; the **delimiters** stop pasted text being mistaken for commands; the quiz asks for **JSON only** so it can be rendered as a real interactive quiz instead of a wall of text; temperature is low (0.3) for faithful summaries on models that allow it (current Claude models and some OpenAI ones only accept their default, so it is left out there).

## Validation and error handling

| Situation | What happens |
|---|---|
| Empty / whitespace input | warning, no API call |
| Too short / too long (limit 12,000 characters) | warning with the numbers |
| Keyboard-mash or symbol-only text | rejected as "not readable text" (other scripts such as Telugu/Hindi are accepted) |
| Bad options (e.g. 99 questions) | rejected before the call |
| Missing key / model | clear message telling the user which setting to add |
| 401 / 403 (bad key; Gemini sends 400) | "The API key was rejected..." |
| 404 (bad model / URL) | "Model or endpoint not found..." |
| 429 / 5xx / timeout / no network | automatic retries with exponential backoff (or the wait the service asks for, up to 20 s), then a plain-language message |
| Model rejects the temperature setting | the request is repeated without it |
| Empty or malformed API reply | clear message, nothing crashes |
| Model returns broken quiz JSON | one automatic retry telling the model what was wrong, then a friendly error |

In every error case the user's text stays in the box so they can simply press the button again. Submitted text is also kept when switching tools, so the same notes can be summarised and then turned into a quiz.

## Tests

```bash
pytest -q
```
Covers validation, the API client against a fake HTTP layer (success, retries, every error code, timeouts, malformed replies), all four tools, and the real Streamlit UI driven headlessly. No network or API key needed.

## Files

`app.py` UI - `tools.py` the four tools - `prompts.py` prompt templates - `validators.py` input and output checks - `llm_client.py` API integration - `mock_llm.py` offline demo mode - `tests/`
