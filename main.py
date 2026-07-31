# Its not real RAG, its more like Naïve Context Injection.

# ==========================================
# STEP 1 - Import Required Libraries
# ==========================================

# Used to access environment variables
import os

# Read PDF files
from pypdf import PdfReader

from tkinter import Tk
from tkinter.filedialog import askopenfilename

# Load variables from the .env file
from dotenv import load_dotenv

# OpenAI SDK (works with Groq)
from openai import OpenAI

# ==========================================
# STEP 2 - Load Environment Variables
# ==========================================

load_dotenv()


# ==========================================
# STEP 3 - Create the AI Client
# ==========================================

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# ==========================================
# STEP 4 - Open the PDF
# ==========================================

# reader = PdfReader("paper.pdf")   # instead make it browse for any file

# ==========================================
# STEP 4 - Select a PDF File
# ==========================================

# Hide the default Tkinter window.
# We only want the file browser dialog.
Tk().withdraw()

# Open a file picker dialog and allow the user
# to select a PDF file from their computer.
pdf_path = askopenfilename(
    title="Select a PDF File",
    filetypes=[("PDF Files", "*.pdf")]
)

# Check if the user selected a file.
if not pdf_path:
    print("No PDF selected. Exiting...")
    exit()

# Open the selected PDF.
reader = PdfReader(pdf_path)

print(f"\nSuccessfully loaded:\n{pdf_path}")

"""
==================================================
How does the File Picker work?
==================================================

Instead of writing

reader = PdfReader("paper.pdf")

we let the user choose the file.

Program

│

▼

Open File Browser

│

▼

User Selects PDF

│

▼

Return File Path

│

▼

PdfReader()

--------------------------------------------------

Example

User selects

Research_Paper.pdf

↓

The file picker returns

C:/Users/Binay/Desktop/Research_Paper.pdf

↓

pdf_path stores this path.

↓

reader = PdfReader(pdf_path)

Now our program can read ANY PDF,
without changing the code.

This makes the application
more flexible and user-friendly.
"""

# ==========================================
# STEP 5 - Explore the PDF
# ==========================================

# Count the total number of pages
total_pages = len(reader.pages)

print(f"\nSelected PDF : {os.path.basename(pdf_path)}")
print(f"Total Pages  : {total_pages}")


"""
==================================================
Understanding reader.pages
==================================================

After opening the PDF,

reader becomes a Python object.

reader

│

├── metadata

├── pages

│      │

│      ├── Page 1

│      ├── Page 2

│      ├── Page 3

│      └── ...

Every page inside the PDF is stored
inside reader.pages.

Since reader.pages behaves like a list,

we can write

len(reader.pages)

to count the total pages.

Example

reader.pages

↓

[
 Page1,
 Page2,
 Page3,
 Page4
]

↓

len(reader.pages)

↓

4

The PDF is now represented
as a Python object that we can
navigate page by page.
"""

# ==========================================
# STEP 6 - Extract Text from the PDF
# ==========================================

# Store the complete text extracted from the PDF.
document_text = ""

# Read every page one by one.
for page in reader.pages:

    # Extract the text from the current page.
    page_text = page.extract_text()

    # Some pages (especially scanned PDFs)
    # may not contain extractable text.
    if page_text:

        # Add the extracted text to the document.
        document_text += page_text + "\n"

# ⭐ Why Do We Check if page_text?
"""
Some PDFs don't contain selectable text.

Example

A scanned document

↓

Image

↓

No extractable text

↓

extract_text()

↓

None


If we directly write

document_text += page.extract_text()

Python may try to do

document_text += None

which causes an error.

So we first check

if page_text

before adding it.

This makes the program safer.
"""

# ==========================================
# STEP 7 - Verify the Extracted Text
# ==========================================

print("\n" + "=" * 60)
print("PDF Text Preview")
print("=" * 60)

# Display only the first 1000 characters
# to avoid flooding the terminal.
print(document_text[:1000])

print("\n...")
print("\nText successfully extracted!")

"""
Why don't we print the entire document?

Some PDFs contain

50 pages

100 pages

200 pages

Printing everything would flood
the terminal.

Instead,

we display only a small preview.

document_text[:1000]

means

Start from character 0

↓

Show the first 1000 characters

↓

Stop

This is called String Slicing.

Syntax

text[start:end]

Examples

text[:100]

↓

First 100 characters

text[:500]

↓

First 500 characters

text[100:200]

↓

Characters 100 to 199

String slicing is one of the most
commonly used techniques in Python.
"""

# ==========================================
# STEP 8 - Create the System Prompt
# ==========================================

SYSTEM_PROMPT = """
You are an AI Research Assistant.

Your task is to answer questions ONLY
using the information provided in the research paper.

Rules:

- Do not make up information.
- If the answer is not present in the paper,
  simply reply:

'I couldn't find that information in the provided paper.'

- Keep answers clear and concise.
"""


"""
====================================================
Why do we need a System Prompt?
====================================================

Without a System Prompt

↓

User

"What is the conclusion?"

↓

LLM

May answer from its own knowledge.

----------------------------------------------------

With a System Prompt

↓

"You are only allowed to use
the research paper."

↓

LLM

Uses the paper instead of
its own memory.

----------------------------------------------------

This reduces hallucinations
and keeps the chatbot focused
on the uploaded document.
"""

# ==========================================
# STEP 9 - Conversation Memory
# ==========================================

messages = [
    {
        "role": "system",
        "content": SYSTEM_PROMPT
    }
]

"""
messages

↓

System

↓

User

↓

Assistant

↓

User

↓

Assistant

Exactly the same memory architecture
as Project 5.

The only difference is that the
System Prompt now describes
how to answer questions
about the research paper.
"""

# ==========================================
# STEP 10 - Start the Chat
# ==========================================

EXIT_COMMANDS = ["exit", "quit", "bye"]

while True:

    user_question = input("\nAsk a question about the paper: ")

    if not user_question.strip():
        continue

    if user_question.lower() in EXIT_COMMANDS:
        print("\nGoodbye! 👋")
        break
    
    # STEP 11 - Context Injection

    prompt = f"""
    Research Paper

    {document_text}

    ----------------------------------------

    Question

    {user_question}
    """

    """
====================================================
What is Context Injection?
====================================================

Suppose the paper contains

--------------------------------

Introduction

Machine Learning is...

Methodology

We proposed...

Conclusion

The proposed method achieved...

--------------------------------

The user asks

"What is the conclusion?"

Instead of sending only

"What is the conclusion?"

we send

------------------------------------------------

Research Paper

Introduction...

Methodology...

Conclusion...

Question

What is the conclusion?

------------------------------------------------

Now the LLM can answer.

Notice

The model was NOT retrained.

The PDF was NOT uploaded.

The paper simply became part
of the prompt.

This technique is called

Context Injection.
"""

#     messages.append(
#         {
#             "role": "user",
#             "content": prompt
#         }
#     )

#     # step 13 Ask the LLM (streaming)
#     response = client.chat.completions.create(
#     model="llama-3.3-70b-versatile",
#     messages=messages,
#     stream=True
# )

# Since our goal is to teach Context Injection, not conversation memory, 
# I would actually remove memory entirely from this project.
# Instead of maintaining a growing messages list, build a fresh request for every question.


    current_messages = [
    {
        "role": "system",
        "content": SYSTEM_PROMPT
    },
    {
        "role": "user",
        "content": prompt
    }
]

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=current_messages,
        stream=True
    )



    # step 14 Stream the response
    assistant_reply = ""

    print("\nAssistant: ", end="", flush=True)

    for chunk in response:

        token = chunk.choices[0].delta.content

        if token:
            print(token, end="", flush=True)
            assistant_reply += token

    print()


    # step 15 save assistant memory
#     messages.append(
#     {
#         "role": "assistant",
#         "content": assistant_reply
#     }
# )
    
