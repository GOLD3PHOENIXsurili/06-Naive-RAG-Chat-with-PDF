"""
================================================================================
PROJECT 6 — CONTEXT INJECTION (a.k.a. "Naive RAG")
================================================================================

WHAT THIS PROJECT DOES
-----------------------
This is a command-line "Chat with your PDF" tool. You pick any PDF on your
computer, the script extracts all the text from it, and then you can ask
questions about that document. An LLM (via Groq's free/fast API) answers
using ONLY the content of the PDF — not its own general knowledge.

WHY IT'S CALLED "NAIVE" CONTEXT INJECTION (NOT REAL RAG)
-----------------------------------------------------------
Real RAG (Retrieval-Augmented Generation) pipelines:
    1. Split the document into small chunks
    2. Convert each chunk into a vector embedding
    3. Store those embeddings in a vector database (e.g. Chroma, Pinecone)
    4. On each question, *retrieve* only the most relevant chunks
    5. Feed just those chunks (not the whole document) to the LLM

This project skips steps 1–4 entirely. It just dumps the ENTIRE extracted
PDF text into the prompt every single time you ask a question. That's why
it's called "naive" — there's no smart retrieval, no embeddings, no vector
search. It works fine for short documents, but it will eventually hit the
model's context window limit (and burn a lot of tokens) on longer PDFs.

Think of it as the "hello world" of RAG — it teaches you the core idea
(giving an LLM extra knowledge via the prompt) before you add the
complexity of real retrieval.

HIGH-LEVEL FLOW
-----------------
    ┌─────────────────┐
    │  Pick a PDF file  │
    └────────┬─────────┘
             ▼
    ┌─────────────────────┐
    │ Extract all text      │
    │ from every page       │
    └────────┬─────────────┘
             ▼
    ┌─────────────────────────────┐
    │ Loop: ask a question          │
    └────────┬─────────────────────┘
             ▼
    ┌─────────────────────────────────────┐
    │ Build a prompt = full PDF text        │
    │              + the user's question    │
    └────────┬───────────────────────────┘
             ▼
    ┌─────────────────────────────┐
    │ Send to LLM (Groq) & stream   │
    │ the answer back token by token │
    └─────────────────────────────┘

================================================================================
"""

# ==============================================================================
# STEP 1 — IMPORTS
# ==============================================================================
# os            -> lets us read environment variables (like our API key) and
#                  work with file paths.
# PdfReader     -> from the `pypdf` library, used to open and read PDF files.
# tkinter       -> Python's built-in GUI toolkit. We only use the tiny piece
#                  of it that pops up a native "Open File" dialog box.
# dotenv        -> loads secret values (like API keys) from a local .env file
#                  instead of hardcoding them in the script (best practice!).
# OpenAI        -> the official OpenAI Python SDK. Groq's API is designed to
#                  be "OpenAI-compatible", so we can reuse this same SDK and
#                  just point it at Groq's server instead of OpenAI's.
# ==============================================================================

import os
from pypdf import PdfReader
from tkinter import Tk
from tkinter.filedialog import askopenfilename
from dotenv import load_dotenv
from openai import OpenAI


# ==============================================================================
# STEP 2 — LOAD ENVIRONMENT VARIABLES
# ==============================================================================
# This reads a file named `.env` sitting next to this script and loads any
# KEY=VALUE pairs inside it into the environment, so os.getenv() can find them.
#
# Example .env file:
#     GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxx
#
# Why bother with a .env file instead of just pasting the key into the code?
#   - You never accidentally commit your secret key to GitHub.
#   - You can swap keys without touching the code.
# ==============================================================================

load_dotenv()


# ==============================================================================
# STEP 3 — CREATE THE AI CLIENT
# ==============================================================================
# We're using Groq because it's extremely fast (LPU hardware) and has a
# generous free tier — great for learning projects.
#
# Groq exposes an "OpenAI-compatible" endpoint, meaning the request/response
# shape is identical to OpenAI's API. So instead of installing a separate
# `groq` package, we reuse the familiar `openai` SDK and just override:
#   - api_key   -> our Groq key instead of an OpenAI key
#   - base_url  -> Groq's server instead of OpenAI's server
# ==============================================================================

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)


# ==============================================================================
# STEP 4 — LET THE USER PICK A PDF FILE
# ==============================================================================
# Instead of hardcoding a filename like "paper.pdf", we open a native file
# browser so the user can select ANY PDF on their machine. This makes the
# tool reusable for any document, not just one specific file.
#
#   Tk().withdraw()   -> creates a hidden root window. We don't want a full
#                        blank application window to appear — only the
#                        file-picker dialog itself.
#   askopenfilename() -> opens the OS-native "Open File" dialog and returns
#                        the full path of whatever file the user selects
#                        (or an empty string if they cancel).
# ==============================================================================

Tk().withdraw()

pdf_path = askopenfilename(
    title="Select a PDF File",
    filetypes=[("PDF Files", "*.pdf")],
)

# Guard clause: if the user closed the dialog without picking a file,
# pdf_path will be an empty string. Exit gracefully instead of crashing
# later when we try to open a non-existent file.
if not pdf_path:
    print("No PDF selected. Exiting...")
    exit()

reader = PdfReader(pdf_path)
print(f"\nSuccessfully loaded:\n{pdf_path}")


# ==============================================================================
# STEP 5 — EXPLORE THE PDF (BASIC METADATA)
# ==============================================================================
# `reader.pages` behaves like a Python list — one entry per page. So we can
# use the built-in `len()` function to count how many pages the PDF has,
# just like we'd count items in any list.
#
#   reader.pages -> [Page1, Page2, Page3, ...]
#   len(reader.pages) -> total page count
# ==============================================================================

total_pages = len(reader.pages)

print(f"\nSelected PDF : {os.path.basename(pdf_path)}")
print(f"Total Pages  : {total_pages}")


# ==============================================================================
# STEP 6 — EXTRACT TEXT FROM EVERY PAGE
# ==============================================================================
# We loop through every page object and call `.extract_text()` on it, which
# pulls out any selectable/machine-readable text on that page.
#
# IMPORTANT EDGE CASE: scanned PDFs (i.e. a PDF that's really just a stack of
# photographed/scanned images) have NO real text layer — extract_text()
# will return None for those pages. If we blindly did:
#
#     document_text += page.extract_text()
#
# ...Python would crash trying to add a string + None. So we check
# `if page_text:` first, which skips pages that returned nothing.
#
# (Note: this script does NOT do OCR. If you need to read scanned/image-only
#  PDFs, that requires a separate OCR step — e.g. pytesseract.)
# ==============================================================================

document_text = ""

for page in reader.pages:
    page_text = page.extract_text()
    if page_text:
        document_text += page_text + "\n"


# ==============================================================================
# STEP 7 — PREVIEW THE EXTRACTED TEXT
# ==============================================================================
# We only print the first 1000 characters as a sanity check, instead of the
# whole document, so we don't flood the terminal on long PDFs.
#
#   text[:1000]  -> "string slicing": start at character 0, stop at 1000.
# ==============================================================================

print("\n" + "=" * 60)
print("PDF Text Preview")
print("=" * 60)
print(document_text[:1000])
print("\n...")
print("\nText successfully extracted!")


# ==============================================================================
# STEP 8 — DEFINE THE SYSTEM PROMPT
# ==============================================================================
# The system prompt sets the *rules of the game* for the LLM before any user
# question ever arrives. Without it, the model might answer using its own
# general training knowledge instead of the paper you gave it.
#
# By explicitly instructing it to:
#   - only use the provided paper
#   - admit when it doesn't know
#   - stay concise
# ...we reduce hallucinations and keep answers grounded in YOUR document.
# ==============================================================================

SYSTEM_PROMPT = """
You are an AI Research Assistant.

Your task is to answer questions ONLY using the information provided in the
research paper.

Rules:
- Do not make up information.
- If the answer is not present in the paper, simply reply:
  "I couldn't find that information in the provided paper."
- Keep answers clear and concise.
"""


# ==============================================================================
# STEP 9 — CHAT LOOP SETUP
# ==============================================================================
# A quick note on design: this version intentionally does NOT keep a growing
# `messages` history across turns (unlike a typical chatbot). Since the goal
# here is to demonstrate CONTEXT INJECTION — not multi-turn conversation
# memory — every question gets a completely fresh request containing:
#   [system prompt] + [full PDF text] + [this one question]
#
# This keeps the lesson focused: one concept at a time.
# (If you wanted to combine this with memory from Project 5, you'd append
#  each question/answer to a running `messages` list instead.)
# ==============================================================================

EXIT_COMMANDS = ["exit", "quit", "bye"]


# ==============================================================================
# STEP 10 — MAIN CHAT LOOP
# ==============================================================================
while True:

    user_question = input("\nAsk a question about the paper: ")

    # Ignore empty input (user just pressed Enter) and re-prompt.
    if not user_question.strip():
        continue

    # Let the user gracefully exit the loop.
    if user_question.lower() in EXIT_COMMANDS:
        print("\nGoodbye! 👋")
        break

    # --------------------------------------------------------------------
    # STEP 11 — CONTEXT INJECTION
    # --------------------------------------------------------------------
    # This is the heart of the whole project. Instead of sending just the
    # user's raw question to the LLM, we glue the ENTIRE PDF text in front
    # of it inside one big prompt string:
    #
    #     Research Paper
    #     <...thousands of words from the PDF...>
    #     ----------------------------------------
    #     Question
    #     <the user's question>
    #
    # The model was never "trained" on this PDF and the file was never
    # uploaded anywhere — the text simply became part of the prompt for
    # this one request. That's Context Injection in a nutshell.
    # --------------------------------------------------------------------

    prompt = f"""
    Research Paper

    {document_text}

    ----------------------------------------

    Question

    {user_question}
    """

    # Build a brand-new message list for THIS question only (no memory
    # carried over from previous turns — see the note in Step 9).
    current_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    # --------------------------------------------------------------------
    # STEP 12 — CALL THE LLM (STREAMING)
    # --------------------------------------------------------------------
    # `stream=True` tells the API to send the response back piece by piece
    # (token by token) instead of waiting for the full answer to be ready.
    # This lets us print the answer as it's being generated, giving a
    # much snappier, "live typing" feel — the same effect you see in
    # ChatGPT / Claude's own chat interfaces.
    # --------------------------------------------------------------------

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=current_messages,
        stream=True,
    )

    # --------------------------------------------------------------------
    # STEP 13 — STREAM THE RESPONSE TO THE TERMINAL
    # --------------------------------------------------------------------
    # Each `chunk` in the stream contains a tiny fragment ("token") of the
    # answer. We print each fragment immediately (flush=True forces it to
    # appear right away instead of being buffered) and also collect the
    # full reply in `assistant_reply` in case we want to use/save it later.
    # --------------------------------------------------------------------

    assistant_reply = ""
    print("\nAssistant: ", end="", flush=True)

    for chunk in response:
        token = chunk.choices[0].delta.content
        if token:
            print(token, end="", flush=True)
            assistant_reply += token

    print()  # move to a new line once the answer finishes streaming




## 2nd version

# ==============================================================================
# Project 6 — Chat with a PDF using Naive Context Injection
#
# This project demonstrates the core idea behind Retrieval-Augmented
# Generation (RAG) by injecting the ENTIRE PDF into the prompt on every
# question. It intentionally avoids chunking, embeddings, and vector
# databases — those are introduced in Project 7, once you've seen with
# your own eyes why they're needed.
# ==============================================================================


# ==============================================================================
# STEP 1 — Import Required Libraries
# ==============================================================================

# Used to access environment variables and file paths
import os

# Reads PDF files and lets us pull text out of them
from pypdf import PdfReader

# Native OS file-picker dialog
from tkinter import Tk
from tkinter.filedialog import askopenfilename

# Loads secret values (like API keys) from a local .env file
from dotenv import load_dotenv

# OpenAI SDK — Groq's API is OpenAI-compatible, so we reuse this same SDK
from openai import OpenAI


# ==============================================================================
# STEP 2 — Load Environment Variables
# ==============================================================================
# Reads a .env file sitting next to this script and loads any KEY=VALUE
# pairs from it into the environment, so os.getenv() can find them.
#
#   .env file:
#       GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxx
# ==============================================================================

load_dotenv()


# ==============================================================================
# STEP 3 — Create the AI Client
# ==============================================================================
# Groq is used here for speed and a generous free tier. Its API is
# "OpenAI-compatible" — same request/response shape as OpenAI — so instead
# of installing a separate `groq` package, we point the openai SDK at
# Groq's server by overriding api_key and base_url.
# ==============================================================================

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)


# ==============================================================================
# STEP 4 — Select a PDF File
# ==============================================================================
# Instead of hardcoding a filename, we open a native file browser so the
# user can select ANY PDF on their machine.
#
#   Tk().withdraw()   -> hides the blank root window; we only want the
#                        file-picker dialog itself.
#   askopenfilename() -> returns the full path of the selected file
#                        (or an empty string if the user cancels).
# ==============================================================================

Tk().withdraw()

pdf_path = askopenfilename(
    title="Select a PDF File",
    filetypes=[("PDF Files", "*.pdf")],
)

if not pdf_path:
    print("No PDF selected. Exiting...")
    exit()

reader = PdfReader(pdf_path)
print(f"\nSuccessfully loaded:\n{pdf_path}")


# ==============================================================================
# STEP 5 — Explore the PDF
# ==============================================================================
# reader.pages behaves like a Python list — one entry per page — so we can
# use len() on it just like any other list to count total pages.
# ==============================================================================

total_pages = len(reader.pages)

print(f"\nSelected PDF : {os.path.basename(pdf_path)}")
print(f"Total Pages  : {total_pages}")


# ==============================================================================
# STEP 6 — Extract Text from the PDF
# ==============================================================================
# We loop through every page and call .extract_text() on it. Scanned PDFs
# (photographed/image-only pages) have no real text layer, so extract_text()
# returns None for those. Adding None to a string would crash the program,
# so we check `if page_text:` before appending it.
#
# Note: this does NOT do OCR. Scanned/image-only PDFs need a separate OCR
# step (e.g. pytesseract) before their content can be extracted this way.
# ==============================================================================

document_text = ""

for page in reader.pages:
    page_text = page.extract_text()
    if page_text:
        document_text += page_text + "\n"


# ==============================================================================
# STEP 7 — Verify the Extracted Text
# ==============================================================================
# We only preview the first 1000 characters (string slicing: text[:1000])
# so long PDFs don't flood the terminal.
# ==============================================================================

print("\n" + "=" * 60)
print("PDF Text Preview")
print("=" * 60)
print(document_text[:1000])
print("\n...")
print("\nText successfully extracted!")


# ==============================================================================
# STEP 8 — Create the System Prompt
# ==============================================================================
# The system prompt sets the rules of the game BEFORE any question arrives.
# Without it, the model might answer from its own general training
# knowledge instead of the paper you gave it. This keeps answers grounded
# in the document and reduces hallucinations.
# ==============================================================================

SYSTEM_PROMPT = """
You are an AI Research Assistant.

Your task is to answer questions ONLY using the information provided in the
research paper.

Rules:
- Do not make up information.
- If the answer is not present in the paper, simply reply:
  "I couldn't find that information in the provided paper."
- Keep answers clear and concise.
"""


# ==============================================================================
# STEP 9 — Build a Fresh Request Per Question
# ==============================================================================
# Unlike Project 3 and Project 5, this project does NOT keep a growing
# conversation history. Every question is handled independently.
#
# Why? Because if we appended each question AND each answer to a running
# `messages` list — while also re-injecting the full paper into every new
# user turn — the paper would end up duplicated in the conversation once
# per question:
#
#       messages = [
#           system,
#           paper + question 1,   answer 1,
#           paper + question 2,   answer 2,
#           paper + question 3,   answer 3,   <-- 3 copies of the paper!
#       ]
#
# That's exactly what happened during development of this project: the
# first question worked fine, but the second one failed with a Groq API
# error —
#
#     openai.APIStatusError: Error code: 413 - Request too large ...
#     'Limit 12000, Requested 16566' (tokens per minute)
#
# — because the paper's text was silently piling up inside `messages` on
# every turn. See the "Project Limitation" note near the bottom of this
# file (and the README) for the full breakdown of why this happens and
# how real RAG systems avoid it.
#
# The fix used here: build a brand-new, throwaway message list for each
# question, containing only:
#
#       System Prompt + Full Paper + THIS Question
#
# and nothing from previous turns. Conversation memory returns in a later
# project, combined with a smarter (chunk-based) retrieval design so the
# paper is no longer sent in full every time.
# ==============================================================================

EXIT_COMMANDS = ["exit", "quit", "bye"]


# ==============================================================================
# STEP 10 — Main Chat Loop
# ==============================================================================
while True:

    user_question = input("\nAsk a question about the paper: ")

    if not user_question.strip():
        continue

    if user_question.lower() in EXIT_COMMANDS:
        print("\nGoodbye! 👋")
        break

    # --------------------------------------------------------------------
    # STEP 11 — Context Injection
    # --------------------------------------------------------------------
    # This is the core idea of the whole project. Instead of sending just
    # the user's raw question, we glue the ENTIRE PDF text in front of it:
    #
    #     Research Paper
    #     <...full extracted text...>
    #     ----------------------------------------
    #     Question
    #     <the user's question>
    #
    # The model was never trained on this PDF and the file was never
    # uploaded anywhere — the text simply becomes part of THIS prompt.
    # That's Context Injection.
    # --------------------------------------------------------------------

    context_prompt = f"""
    Research Paper

    {document_text}

    ----------------------------------------

    Question

    {user_question}
    """

    # --------------------------------------------------------------------
    # STEP 12 — Prepare the Request
    # --------------------------------------------------------------------
    # current_messages holds ONLY this request — system prompt, full
    # paper, and the current question. It is built fresh every loop
    # iteration and discarded right after. Nothing from earlier turns is
    # carried forward, so the paper is never duplicated in the request.
    # --------------------------------------------------------------------

    current_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": context_prompt},
    ]

    # --------------------------------------------------------------------
    # STEP 13 — Ask the LLM (Streaming)
    # --------------------------------------------------------------------
    # stream=True tells the API to send the response back piece by piece
    # ("tokens") instead of waiting for the full answer to be ready, so we
    # can print it live as it's generated.
    # --------------------------------------------------------------------

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=current_messages,
        stream=True,
    )

    # --------------------------------------------------------------------
    # STEP 14 — Stream the Response to the Terminal
    # --------------------------------------------------------------------

    assistant_reply = ""
    print("\nAssistant: ", end="", flush=True)

    for chunk in response:
        token = chunk.choices[0].delta.content
        if token:
            print(token, end="", flush=True)
            assistant_reply += token

    print()

    # --------------------------------------------------------------------
    # STEP 15 — (Intentionally) No Memory Saved
    # --------------------------------------------------------------------
    # assistant_reply is discarded once printed. We do NOT append it (or
    # the question) to any running history — see Step 9 for why.
    # --------------------------------------------------------------------


# ==============================================================================
# STEP 16 — Project Limitation (read this before you build Project 7)
# ==============================================================================
"""
This project sends the ENTIRE research paper to the LLM every single time
the user asks a question.

That works fine for a short PDF. It breaks down for a long one:

    200-page PDF
         │
         ▼
    Entire Paper  ──────────►  sent again for Question 1
    Entire Paper  ──────────►  sent again for Question 2
    Entire Paper  ──────────►  sent again for Question 3
         │
         ▼
    ❌ Huge token cost — you pay for the whole paper, every time
    ❌ Slow — more tokens = more time to process
    ❌ Context window limit — eventually the paper alone won't fit
    ❌ Wasteful — 95% of the paper is usually irrelevant to any one question

This is "naive" context injection: simple, honest, and a perfect teaching
tool — but not how production systems chat with 500-page PDFs.

Project 7 fixes this with real retrieval:

    Paper
      │
      ▼
    Chunking              (split into small overlapping pieces)
      │
      ▼
    Embeddings            (convert each chunk into a vector)
      │
      ▼
    Vector Database        (store all those vectors)
      │
      ▼
    Retrieve Relevant Chunks   (only for THIS question)
      │
      ▼
    LLM

Instead of sending the whole paper, only the handful of chunks that are
actually relevant to the question get sent. That's the difference between
"naive context injection" and real Retrieval-Augmented Generation.
"""


# ==============================================================================
# Final Architecture — Project 6
# ==============================================================================
"""
                    User
                      │
                      ▼
              Ask Question
                      │
                      ▼
             Build Context Prompt
        ┌────────────────────┐
        │                    │
        │ Research Paper     │
        │        +           │
        │ User Question      │
        └────────────────────┘
                      │
                      ▼
                 Groq API
                      │
                      ▼
          Stream Response
                      │
                      ▼
            Display Answer

  (No memory is kept — this whole box repeats fresh for every question.)
"""








