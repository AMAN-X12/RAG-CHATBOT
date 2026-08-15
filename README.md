# Beauty Store RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built around a beauty-store knowledge base. The project explores how semantic embeddings, vector search, and language models can be combined to retrieve relevant business information and generate natural-language responses.

The project was built to understand the core components behind modern RAG systems, starting from raw business data and progressing through embedding generation, vector indexing, semantic retrieval, and answer generation.

---

## Overview

A traditional chatbot often relies on predefined questions and answers. That approach becomes difficult to maintain when the amount of business information grows.

This project takes a different approach.

Instead of manually mapping every possible question to an answer, the chatbot stores information as a knowledge base and uses semantic search to find information related to a user's question.

The overall idea is:

```text
Beauty Store Knowledge Base
            ↓
      Text Processing
            ↓
       Embeddings
            ↓
       FAISS Index
            ↓
      User Question
            ↓
   Question Embedding
            ↓
     Similarity Search
            ↓
   Relevant Information
            ↓
       Language Model
            ↓
         Answer
```

This architecture is commonly known as **Retrieval-Augmented Generation (RAG)**.

---

## Approaches Explored

Two retrieval approaches were implemented while building the project.

### 1. Sentence Transformers + FAISS

The first approach uses:

- `all-MiniLM-L6-v2`
- Sentence Transformers
- FAISS

The knowledge-base paragraphs are converted into **384-dimensional embeddings**.

When a user asks a question, the question is embedded using the same model. FAISS then searches for the closest document embeddings.

```text
Knowledge Base
      ↓
Sentence Transformer
      ↓
384D Embeddings
      ↓
FAISS
      ↑
Question Embedding
      ↑
User Question
```

This approach provides a relatively simple way to perform semantic retrieval.

---

### 2. Dense Passage Retrieval (DPR) + FAISS

The second approach uses **Dense Passage Retrieval (DPR)**.

Unlike the Sentence Transformer approach, DPR uses separate models for questions and documents:

```text
Document
   ↓
DPR Context Encoder
   ↓
Document Embedding


Question
   ↓
DPR Question Encoder
   ↓
Question Embedding
```

Both representations are then compared using FAISS.

The DPR implementation produces **768-dimensional embeddings** and retrieves the most relevant passages from the knowledge base.

The retrieved passages can then be provided to a language model for answer generation.

---

## Which Approach Is Used?

The project currently keeps **both approaches** because they demonstrate two different ways of implementing semantic retrieval.

For the simpler retrieval pipeline, **Sentence Transformers + FAISS** is the preferred approach in this project because it is lightweight, easier to understand, and provides a straightforward semantic-search pipeline.

The **DPR implementation** is included as an additional experiment to explore a retrieval architecture specifically designed for question-to-passage retrieval.

The two implementations therefore serve different purposes:

```text
Sentence Transformers
        ↓
Simple semantic retrieval


DPR
        ↓
Specialized question-passage retrieval
```

Keeping both implementations also makes it possible to compare the approaches rather than treating RAG as a single fixed technique.

---

## RAG Pipeline

The project can be understood as two major stages:

### Retrieval

The retrieval stage finds information relevant to the user's question.

```text
User Question
      ↓
Embedding Model
      ↓
Vector Representation
      ↓
FAISS Similarity Search
      ↓
Relevant Paragraphs
```

### Generation

The generation stage uses the retrieved information to produce a natural-language response.

```text
Retrieved Context
       +
User Question
       ↓
Language Model
       ↓
Generated Response
```

Combining these two stages gives:

```text
        USER QUESTION
              ↓
       Question Embedding
              ↓
          FAISS Search
              ↓
      Relevant Context
              ↓
       Context + Question
              ↓
         Language Model
              ↓
            ANSWER
```

---

## Knowledge Base

The example knowledge base is stored in:

```text
beautyData.txt
```

It contains sample information for a beauty-store chatbot, such as:

- Product information
- Product usage
- Skincare information
- Shipping
- Returns
- Store policies
- Frequently asked questions

Each paragraph is treated as an individual piece of information that can be embedded and retrieved.

For example, the knowledge base may contain information such as:

```text
Returns are accepted within 30 days of delivery.
Products must be unopened and in their original packaging.
```

A user does not have to ask the exact same question.

For example:

```text
Can I send a product back?
```

can still retrieve the relevant return-policy paragraph because the system compares the semantic representations of the texts rather than relying only on exact keyword matching.

---

## Embeddings

Embeddings convert text into numerical vectors that capture semantic information.

For example:

```text
"What is your return policy?"
```

is transformed into a vector representation.

The same process is applied to the paragraphs in the knowledge base.

Texts with related meanings can then be compared mathematically.

In the Sentence Transformer implementation:

```text
Text
 ↓
all-MiniLM-L6-v2
 ↓
384-dimensional vector
```

In the DPR implementation:

```text
Text
 ↓
DPR Context Encoder
 ↓
768-dimensional vector
```

These vectors are what FAISS searches.

---

## FAISS Vector Search

FAISS is used as the vector similarity-search component.

Once the knowledge-base embeddings have been generated, they are stored in a FAISS index.

When a question is asked:

```text
Question
   ↓
Question Embedding
   ↓
FAISS
   ↓
Closest Vectors
   ↓
Original Paragraphs
```

The retrieved vector indexes correspond to the original paragraphs in `beautyData.txt`.

This allows the system to return the actual human-readable information instead of just returning numerical vectors.

---

## GPT-2 Generation

The DPR implementation also demonstrates the generation part of the RAG pipeline using GPT-2.

GPT-2 is loaded through Hugging Face Transformers:

```text
Retrieved Context
       +
User Question
       ↓
      GPT-2
       ↓
Generated Answer
```

The important distinction is that **DPR is responsible for retrieval**, while **GPT-2 is responsible for text generation**.

This demonstrates the separation between the retrieval and generation components of a RAG system.

---

## Technologies

- **Python** — Main programming language
- **Sentence Transformers** — Semantic text embeddings
- **DPR** — Dense passage retrieval
- **FAISS** — Vector similarity search
- **PyTorch** — Deep-learning framework used by the transformer models
- **Hugging Face Transformers** — Pretrained transformer models
- **NumPy** — Numerical array processing

---

## Project Structure

```text
beauty-store-rag-chatbot/
│
├── beautyData.txt
│
├── RagWithSentenceTransformer.py
│
├── ragWithDPRModels.py
│
├── embeddings/
│
├── requirements.txt
│
├── .gitignore
│
└── README.md
```

### `beautyData.txt`

Contains the example beauty-store knowledge base.

### `RagWithSentenceTransformer.py`

Implements semantic retrieval using Sentence Transformers and FAISS.

### `ragWithDPRModels.py`

Implements retrieval using DPR and FAISS and demonstrates connecting the retrieved contexts with GPT-2 for answer generation.

### `embeddings/`

Contains generated FAISS indexes used for vector retrieval.

---

## Running the Project

Clone the repository:

```bash
git clone https://github.com/AMAN-X12/beauty-store-rag-chatbot.git
```

Move into the project:

```bash
cd beauty-store-rag-chatbot
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Then run either implementation.

### Sentence Transformer approach

```bash
python RagWithSentenceTransformer.py
```

### DPR approach

```bash
python ragWithDPRModels.py
```

The programs will load the knowledge base, generate/load the required embeddings and indexes, and allow a question to be entered for retrieval.

---

## Example

A user could ask:

```text
What is the return policy?
```

The system processes the question:

```text
User Question
      ↓
Question Embedding
      ↓
FAISS Search
      ↓
Relevant Beauty Store Information
```

The retrieved information can then be used by the generation component to formulate a response.

---

## What This Project Demonstrates

This project focuses on understanding the individual components that make up a RAG system:

- How text is converted into embeddings
- How semantic similarity differs from keyword matching
- How vector indexes are created with FAISS
- How user questions are converted into searchable vectors
- How relevant documents are retrieved
- How DPR differs from general-purpose sentence embeddings
- How retrieved context can be passed to a language model
- How retrieval and generation work together in a RAG pipeline

---

## Future Improvements

The current implementation focuses on understanding the core RAG pipeline.

Possible improvements include:

- Improving document chunking
- Experimenting with different embedding models
- Comparing retrieval accuracy between Sentence Transformers and DPR
- Retrieving multiple relevant contexts
- Improving the generation model
- Adding conversation history
- Adding a web interface
- Exposing the RAG pipeline through an API
- Adding retrieval and answer-quality evaluation

---

## Project Goal

The main goal of this project is to build a practical understanding of **Retrieval-Augmented Generation**, from the original knowledge base all the way to retrieving relevant information and generating an answer.

Rather than treating RAG as a black box, the project explores its individual components and compares different retrieval approaches.
