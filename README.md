# Project 6 — Chat with a PDF using Naive Context Injection

> *"It's not real RAG — it's more like naive Context Injection."*

Ask questions about any PDF, straight from your terminal. The LLM answers
using **only** the content of your document — no hallucinated outside
knowledge, no fine-tuning, no file upload to any AI provider, no vector
database. This project is the conceptual bridge between "simple LLM chat
app" and "real RAG system" — it deliberately builds the simplest, most
naive version of *document-aware AI* first, so you feel exactly where it
breaks before you're handed the fix (chunking + embeddings + vector
databases) in Project 7.

This is Project 6 in a self-taught AI Agents / AI Engineering roadmap. It
builds directly on the "conversation memory" pattern from Project 5, but
strips memory back out to isolate one new concept: **Context Injection**.

```
Project 3 → Conversation Memory
Project 5 → Streaming + Memory combined
Project 6 → Context Injection            ← you are here
Project 7 → Chunking + Embeddings + Vector DB → Real RAG
```

---

## Table of Contents

1. [What this project does](#1-what-this-project-does)
2. [What problem does this solve?](#2-what-problem-does-this-solve)
3. [What is a PDF, really?](#3-what-is-a-pdf-really)
4. [How pypdf extracts text](#4-how-pypdf-extracts-text)
5. [Why an LLM can't just "read" your PDF](#5-why-an-llm-cant-just-read-your-pdf)
6. [What is Context Injection?](#6-what-is-context-injection)
7. [Key concepts explained](#7-key-concepts-explained)
8. [Full architecture diagram](#8-full-architecture-diagram)
9. [The bug that taught this whole lesson](#9-the-bug-that-taught-this-whole-lesson)
10. [Why naive context injection works — at first](#10-why-naive-context-injection-works--at-first)
11. [Why naive context injection eventually fails](#11-why-naive-context-injection-eventually-fails)
12. [Why embeddings exist](#12-why-embeddings-exist)
13. [Why vector databases exist](#13-why-vector-databases-exist)
14. [The complete journey: 0 → real RAG](#14-the-complete-journey-0--real-rag)
15. [Setup & usage](#15-setup--usage)
16. [Project files](#16-project-files)
17. [What's next: Project 7](#17-whats-next-project-7)

---

## 1. What this project does

You run the script, a native file-browser window pops up, you pick any PDF
on your computer, and the program:

1. Opens the PDF and extracts every page's text.
2. Lets you ask questions about it in a loop, right in the terminal.
3. Answers **using only the content of that PDF** — not the model's own
   general knowledge — and streams the answer back live, token by token.
4. Says *"I couldn't find that information in the provided paper"* if the
   answer genuinely isn't in there, instead of making something up.

No fine-tuning. No file upload to any AI provider. No vector database. The
entire trick is one simple idea: **paste the document's text straight into
the prompt.** That's it. That's the whole "magic."

---

## 2. What problem does this solve?

Out of the box, an LLM only knows what it learned during training. It has
never seen *your* PDF. There are two ways to fix that:

| Approach | What happens | Cost / Complexity |
|---|---|---|
| **Fine-tuning** | Retrain the model on your document | Expensive, slow, overkill for one PDF |
| **Context Injection** | Paste the document's text straight into the prompt | Free, instant, works today |

This project uses the second approach — the cheapest, simplest way to make
an LLM "aware" of a specific document, before you graduate to the more
sophisticated version of the same idea (real RAG) in Project 7.

---

## 3. What is a PDF, really?

A PDF (Portable Document Format) is not a text file — it's a **layout**
format. It describes exactly where each character, image, line, and shape
should be drawn on a page, kind of like a set of precise printing
instructions rather than a stream of words.

This matters because it means:

- **Most PDFs (text-based)** *do* contain the underlying text as data
  alongside the layout instructions — so a program can extract it.
- **Scanned PDFs** are really just photographs of pages, saved as images
  and wrapped in a PDF container. There's no text data at all — only
  pixels. To a computer, that page is just a picture, no different from a
  `.jpg`. Extracting "text" from it requires OCR (Optical Character
  Recognition) — a different technology entirely, not covered by this
  project.

That's why the code has this small but important safety check:

```python
page_text = page.extract_text()
if page_text:
    document_text += page_text + "\n"
```

For a scanned page, `extract_text()` returns `None` — there's no text to
find. Skipping `None` pages avoids a crash and quietly handles PDFs that
mix real text pages with scanned image pages.

---

## 4. How pypdf extracts text

`pypdf` opens the PDF's internal structure and walks through it page by
page. Conceptually:

```
PdfReader(pdf_path)
        │
        ▼
   reader.pages   ← behaves like a Python list
        │
        ├── Page 1 ──► .extract_text() ──► "IEEE CONTROL SYSTEMS..."
        ├── Page 2 ──► .extract_text() ──► "...methodology section..."
        ├── Page 3 ──► .extract_text() ──► "...results..."
        └── ...
```

Because `reader.pages` behaves like a list, everyday list operations just
work:

```python
len(reader.pages)      # total page count
reader.pages[0]         # the first page
for page in reader.pages:   # loop through every page
    ...
```

Each page's `.extract_text()` call returns a plain Python string — pypdf
handles the messy internal PDF format for you and gives back readable
text. Concatenating every page's text together (with `document_text += ...`)
gives you one long string containing the entire document — exactly what
gets injected into the prompt later.

---

## 5. Why an LLM can't just "read" your PDF

This trips up a lot of beginners, so it's worth being explicit:

- An LLM is a **text-in, text-out** function. It has no eyes, no file
  system, and no built-in "open this PDF" capability.
- When you "upload a PDF" to a chat app like ChatGPT or Claude's own
  interface, what's *actually* happening behind the scenes is: the app
  extracts the text (or images) from the PDF, and injects that content
  into the conversation for you, invisibly. The model itself still only
  ever sees text (and sometimes images) in the prompt.
- This project makes that hidden step visible and manual: you extract the
  text yourself with `pypdf`, and you inject it into the prompt yourself.
  There is no secret PDF-reading superpower inside the LLM — it's context
  injection all the way down.

---

## 6. What is Context Injection?

**Context Injection** is the technique of pasting extra information
directly into the prompt so the model can use it while generating an
answer — even though the model was never trained on that specific
information and no file was ever "uploaded" anywhere.

Example. Suppose the paper contains:

```
Introduction
Machine Learning is...

Methodology
We proposed...

Conclusion
The proposed method achieved...
```

The user asks: *"What is the conclusion?"*

Instead of sending only the question, the code builds this combined prompt:

```
Research Paper

Introduction...
Methodology...
Conclusion...

----------------------------------------

Question

What is the conclusion?
```

The model reads this whole block as its input and can now answer, because
the answer is literally sitting right there in front of it. The model was
never retrained. The PDF file itself never left your computer. The paper's
*text* simply became part of *this one prompt*.

That's the entire concept behind Context Injection — and, at a much more
sophisticated level, it's also the core idea behind real RAG. The
difference is only in *how much* text gets injected, and *how it's
selected* (see §12–§13).

---

## 7. Key concepts explained

A quick-reference glossary for the ideas this project rests on.

### System Prompt
A hidden instruction sent before the user ever types anything. It tells
the model **how to behave** — in this case: *"Only answer from the paper I
give you, and say so honestly if the answer isn't in there."* This is what
stops the model from making things up (hallucinating).

### Context Injection
The technique of pasting extra information (here: the whole PDF's text)
directly into the prompt, so the model can "read" it as part of the
conversation — even though it was never trained on it and no file was
ever uploaded anywhere. (Full walkthrough in §6.)

### Streaming
Instead of waiting several seconds for the *entire* answer and then
dumping it on screen all at once, `stream=True` returns the answer in
small pieces ("tokens") as they're generated — giving the live,
typewriter-style effect you're used to seeing in chat apps like ChatGPT
or Claude. In the code, this is the loop that prints each `token` the
moment it arrives instead of waiting for `response` to fully complete.

### Why no conversation memory this time?
Project 5 introduced a growing `messages` list so the model could
remember earlier turns. This project **intentionally removes that** —
every question is sent fresh, with no memory of previous questions — so
that the only new idea you have to focus on is context injection, not two
concepts at once. (The full story of why this matters — including the
crash it caused — is in §9.)

---

## 8. Full architecture diagram

```
                          ┌───────────────────────┐
                          │       User picks a      │
                          │         PDF file         │
                          └───────────┬─────────────┘
                                      ▼
                          ┌───────────────────────┐
                          │  pypdf extracts text     │
                          │  from every page          │
                          └───────────┬─────────────┘
                                      ▼
                          ┌───────────────────────┐
                          │   document_text          │
                          │   (entire paper as one   │
                          │    long string)           │
                          └───────────┬─────────────┘
                                      ▼
                    ┌─────────────────────────────────┐
                    │        Ask a Question              │
                    └─────────────────┬─────────────────┘
                                      ▼
              ┌───────────────────────────────────────────┐
              │           Build Context Prompt                │
              │  ┌─────────────────────────────────────┐  │
              │  │ System Prompt                          │  │
              │  │      +                                  │  │
              │  │ Entire Research Paper                   │  │
              │  │      +                                  │  │
              │  │ Current User Question                   │  │
              │  └─────────────────────────────────────┘  │
              └─────────────────┬───────────────────────────┘
                                      ▼
                          ┌───────────────────────┐
                          │       Groq API           │
                          │  (llama-3.3-70b-versatile)│
                          └───────────┬─────────────┘
                                      ▼
                          ┌───────────────────────┐
                          │   Stream Response         │
                          │   token by token           │
                          └───────────┬─────────────┘
                                      ▼
                          ┌───────────────────────┐
                          │    Display Answer         │
                          └───────────┬─────────────┘
                                      ▼
                    (loop back up for the next question —
                     no memory of this turn is kept)
```

The most important detail in this diagram: **the loop starts over
completely fresh for every question.** Nothing from a previous turn is
carried forward. Why that matters is the entire subject of the next
section — and it comes from a real bug hit while building this project.

---

## 9. The bug that taught this whole lesson

Here's what actually happened during development — kept in this README
on purpose, because the failure is more educational than the success.

**First question worked fine:**

```
Ask a question about the paper: name all the functions introduced in the paper

Assistant: Based on the provided paper, the following functions are introduced:
1. Fi(t + 1) = ...
2. fi(vi(t)) = ...
...
```

**Second question crashed:**

```
Ask a question about the paper: what about lyapunov function

openai.APIStatusError: Error code: 413 - Request too large for model
llama-3.3-70b-versatile ... tokens per minute (TPM): Limit 12000,
Requested 16566, please reduce your message size and try again.
```

### Why did the first question work but not the second?

The *first version* of this code kept a growing `messages` list and
appended both the user's turn (paper + question) **and** the assistant's
reply to it after every response — a completely reasonable pattern
carried over from earlier "conversation memory" projects. But there was a
hidden problem: the *entire paper* was baked inside every user turn.

```
messages = [ system ]

# after Question 1:
messages = [
    system,
    "paper + question 1",
    "answer 1",
]

# after Question 2 (paper injected AGAIN):
messages = [
    system,
    "paper + question 1",   "answer 1",
    "paper + question 2",   "answer 2",       ← paper appears twice now!
]

# after Question 3:
messages = [
    system,
    "paper + question 1",   "answer 1",
    "paper + question 2",   "answer 2",
    "paper + question 3",   "answer 3",       ← paper appears three times!
]
```

Every single turn re-injected the full paper, and because `messages` kept
*all* previous turns too, the paper's text was silently accumulating in
the background — once per question asked. By question two, the request
already contained the paper twice over, which was enough to blow past
Groq's 12,000-token-per-minute limit (the request needed ~16,566 tokens).

### The fix

Since this project's job is to teach **context injection**, not
**conversation memory**, the fix was to stop keeping *any* history at
all. Every question now builds a completely new, throwaway message list:

```python
current_messages = [
    {"role": "system", "content": SYSTEM_PROMPT},
    {"role": "user", "content": context_prompt},   # paper + THIS question only
]
```

and nothing is appended anywhere afterward. Each request now contains
**exactly one copy** of the paper — never zero, never two, always one —
no matter how many questions you ask in a row.

```
Question 1  →  system + paper + question 1  →  answer 1   (discarded)
Question 2  →  system + paper + question 2  →  answer 2   (discarded)
Question 3  →  system + paper + question 3  →  answer 3   (discarded)
```

This is a genuinely important lesson, not just a bug fix: **mixing
"remember the conversation" with "inject a large document" is a trap**
unless you're deliberate about it. Real chat-with-your-document products
solve this properly (usually by keeping a short conversational history
*separate* from the retrieved document chunks) — but that's more moving
parts than this project needs right now. Project 6 stays laser-focused on
one concept at a time.

---

## 10. Why naive context injection works — at first

For a short document (a few pages, a handful of thousand tokens), stuffing
the entire thing into every prompt is:

- ✅ **Simple** — no extra infrastructure, no extra libraries, no setup
- ✅ **Accurate** — the model can see literally everything, so it can't
  miss context that a smarter (but imperfect) retrieval step might have
  filtered out
- ✅ **Fast to build** — you can go from "empty script" to "working
  chat-with-PDF tool" in under a hundred lines of code

This is exactly why it's a great *first* project on the road to RAG: it
proves the core idea (give the model outside knowledge via the prompt)
with the least amount of machinery possible.

---

## 11. Why naive context injection eventually fails

The same simplicity becomes a liability as the document grows, or as you
try to add features on top of it:

| Limitation | Why it happens | How real RAG fixes it |
|---|---|---|
| ❌ **Fails on very long PDFs** | The whole document must fit inside the model's context window — a 500-page book simply will not fit, no matter how the prompt is written | Chunking + retrieval sends only relevant snippets |
| ❌ **Slower & more expensive per question** | The full document is re-sent with *every single question* | Retrieval sends a small subset, not everything |
| ❌ **Rate limits** | Providers like Groq cap tokens-per-minute; a large document burns through that budget fast — exactly what caused the 413 error in §9 | Fewer tokens per request means far more questions fit inside the same budget |
| ❌ **Signal dilution** | The model has to "search" through the entire paper's text internally to find the relevant part, for every question — most of which is irrelevant to any one question | Only the relevant chunks are shown to the model in the first place |
| ❌ **No OCR support** | `pypdf` only reads real text layers, not scanned images (see §3) | Add a separate OCR step (e.g. `pytesseract`) before extraction |
| ❌ **No memory across questions** | Removed on purpose for this lesson (see §9) | Reintroduce a running history once the document itself isn't duplicated every turn |

The natural question this raises: *"So how does ChatGPT let people chat
with 500-page PDFs, then?"* Answer: it doesn't send the whole book either
— it retrieves only the relevant pieces. That's exactly what Project 7
introduces.

---

## 12. Why embeddings exist

If you can't send the whole document, you need a way to figure out **which
small part of it is actually relevant** to a given question — without a
human manually searching for it.

An **embedding** is a way of converting a piece of text into a list of
numbers (a vector) that captures its *meaning*, not just its exact
wording. Texts with similar meaning end up with vectors that are
mathematically "close" to each other, even if they don't share any of the
same words.

```
"The car's finite-time control law"   ──► embed ──►  [0.12, -0.87, 0.44, ...]
"Lyapunov stability of the platoon"    ──► embed ──►  [0.10, -0.81, 0.39, ...]
"What's the weather today?"             ──► embed ──►  [0.91,  0.03, -0.66, ...]
```

The first two vectors end up close together (both about control theory),
while the third is far away (unrelated topic) — even though none of the
sentences share many exact words. This is what makes it possible to find
*relevant* chunks of a document instead of relying on exact keyword
matches.

---

## 13. Why vector databases exist

Once a long document is split into many small chunks and each chunk is
turned into an embedding, you need somewhere to store all of those vectors
— and, crucially, a fast way to search through them.

A **vector database** (e.g. Chroma, Pinecone, FAISS) is built specifically
for one job: given a new vector (the embedded user question), find the
handful of stored vectors that are closest to it, out of potentially
millions, in milliseconds.

```
Question embedding
        │
        ▼
┌─────────────────────────┐
│      Vector Database       │
│  [chunk 1 vector]           │
│  [chunk 2 vector]           │
│  [chunk 3 vector]  ◄── closest matches
│  [chunk 4 vector]  ◄── closest matches
│  [chunk 5 vector]           │
│  ...  (thousands more)      │
└─────────────────────────┘
        │
        ▼
   Only the top-matching
   chunks get returned
```

Instead of sending the entire book to the LLM, you send only these few
retrieved chunks — dramatically smaller, dramatically more relevant, and
well within any token limit.

---

## 14. The complete journey: 0 → real RAG

Putting §6 through §13 together, here's the full picture, side by side:

```
┌────────────────────────────┐        ┌────────────────────────────────┐
│   PROJECT 6 (this project)   │        │       PROJECT 7 (next up)          │
│   Naive Context Injection      │        │       Real Retrieval-Augmented     │
│                                │        │       Generation (RAG)              │
├────────────────────────────┤        ├────────────────────────────────┤
│                                │        │                                      │
│   Paper                        │        │   Paper                              │
│     │                          │        │     │                                │
│     ▼                          │        │     ▼                                │
│   Extract ALL text              │        │   Split into small Chunks             │
│     │                          │        │     │                                │
│     ▼                          │        │     ▼                                │
│   (nothing else happens          │        │   Convert each Chunk into an          │
│    to the text)                 │        │   Embedding (a vector)                │
│     │                          │        │     │                                │
│     │                          │        │     ▼                                │
│     │                          │        │   Store all vectors in a               │
│     │                          │        │   Vector Database                      │
│     │                          │        │     │                                │
│     ▼                          │        │     ▼                                │
│   Every Question:               │        │   Every Question:                     │
│   Send the ENTIRE paper          │        │   Embed the question, then             │
│   + the question                │        │   Retrieve only the Top-K              │
│                                │        │   most relevant chunks                 │
│     │                          │        │     │                                │
│     ▼                          │        │     ▼                                │
│   LLM                          │        │   LLM  (sees only the relevant          │
│                                │        │        chunks, not the whole paper)     │
│     │                          │        │     │                                │
│     ▼                          │        │     ▼                                │
│   Answer                       │        │   Answer                             │
│                                │        │                                      │
└────────────────────────────┘        └────────────────────────────────┘
```

Nothing about the *fundamental idea* changes between these two projects —
you're still injecting relevant text into the prompt so the model can
answer from it. What changes is **how much text gets injected, and how
intelligently it's chosen.** That's the whole difference between "naive"
and "real" RAG.

---

## 15. Setup & usage

### Prerequisites

```bash
pip install pypdf python-dotenv openai
```

> `tkinter` ships with most standard Python installs. On some Linux
> distros you may need `sudo apt install python3-tk`.

### 1. Get a free Groq API key

Sign up at [console.groq.com](https://console.groq.com) and create an API key.

### 2. Create a `.env` file

In the same folder as `main.py`:

```
GROQ_API_KEY=your_key_here
```

### 3. Run it

```bash
python main.py
```

A file-browser window will pop up — select any PDF (a research paper works
great for testing). Then just start asking questions in the terminal:

```
Ask a question about the paper: What is the main conclusion?
Ask a question about the paper: What methodology did the authors use?
Ask a question about the paper: exit
```

### A note on token limits

Because this project sends the *entire* PDF with every question, very
long or dense PDFs (many dozens of pages) may exceed the model's context
window or your API tier's token-per-minute limit, even with the fix
described in §9. If that happens, it's not a bug in your code — it's the
expected limitation this whole project exists to demonstrate. Try a
shorter document, or move on to Project 7's chunking approach.

---

## 16. Project files

```
project6-context-injection/
├── main.py             # the full, commented, standalone script
├── requirements.txt    # dependencies
├── .env.example         # template for your API key
└── README.md            # this file
```

---

## 17. What's next: Project 7

Project 7 introduces the missing pieces one at a time:

1. **Chunking** — split `document_text` into smaller, overlapping pieces
   (e.g. ~500 words each) instead of treating the whole document as one
   block.
2. **Embeddings** — convert each chunk into a vector using an embedding
   model, so chunks can be compared by *meaning*, not just shared
   keywords.
3. **Vector store** — save those embeddings somewhere searchable, like
   ChromaDB or FAISS.
4. **Real retrieval** — on each question, embed the question too, then
   pull back only the top-matching chunks before injecting them into the
   prompt — instead of the entire document.
5. Optionally, reintroduce **conversation memory** (from Project 5) on top
   of this — now that the document itself is no longer duplicated across
   turns, keeping a short question/answer history becomes safe again.

That progression — naive context injection → chunking → embeddings →
vector search → real RAG — is exactly how production RAG systems are
built up, one concept at a time. You just built (and broke, and fixed) the
first and most important piece of it.
