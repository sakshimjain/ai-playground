# Learning Notes Assistant

A small Python experiment exploring context engineering: what information an AI model receives, how an assistant finds relevant notes, and how it preserves context across conversations.

Companion blog: What Does Your AI Actually See? (https://sakshijain858391.substack.com/p/what-does-your-ai-actually-see)

## What this assistant does

1. Searches three learning notes using embeddings and cosine similarity.
2. Selects notes with a similarity score of at least 0.30.
3. Uses conversation history to rewrite follow up questions for retrieval.
4. Answers using selected notes and conversation context.
5. Summarizes older messages while keeping the latest exchange in full.
6. Saves the summary and recent messages when you type /quit.
7. Loads saved state when the program starts again.

## Files

| File | Purpose |
|---|---|
| main.py | Runs the assistant, including retrieval, conversation history, compaction, and saving and loading state. |
| embedding_experiment.py | Creates embeddings, calculates cosine similarity, and ranks notes. |

The three learning notes are defined directly in main.py. You do not need separate note files.

## Setup

You need Python, an OpenAI API key, and access to suitable OpenAI models. Running the assistant uses API credits.

From the learning-notes-assistant folder:

python3 -m venv .venv
source .venv/bin/activate
python -m pip install openai tiktoken

These commands are for macOS and Linux.

Set your API key in your terminal:

export OPENAI_API_KEY="your_api_key_here"

Before running, check the MODEL setting in main.py. The original experiment uses gpt-6-luna. Replace it with a model available to your account that supports the Responses API and developer messages.

The embedding helper defaults to text-embedding-3-small.

## Run

python main.py

Try these questions in order:

1. What is compaction?
2. Why is it useful?
3. How is compaction different from structured notes?

The program displays the rewritten search question, similarity scores, selected notes, answer, and conversation history.

## Explore compaction

The assistant attempts compaction when history reaches six full messages. It combines older messages with any previous summary and keeps the latest question and answer in full.

Try introducing a fictional project name, an explanation preference, and a deadline. Continue the conversation until compaction occurs, then ask whether the assistant can recall those details.

Inspect the summary and recent messages to see which source contains the answer.

## Save and resume

Type /quit to save and exit.

The program creates:

experiments/conversation_state.json

Start the assistant again and ask:

What did we discuss?

The program loads the saved summary and recent messages. An unexpected exit before /quit does not save the latest changes.

Keep API keys, your local environment, and saved conversations out of the public repository.

## Limitations

This is a learning experiment.

The retrieval threshold of 0.30 is experimental. Similarity scores are not probabilities of relevance.

Compaction uses a message count trigger rather than measuring the complete request's tokens. The current code also experiments with a 20 token summary budget and one retry for oversized summaries. Its token count is an estimate.

Summaries can omit or distort information. A summary that fits the budget is not necessarily accurate or complete.

The code represents the evolved assistant. Earlier instruction only and keyword search versions discussed in the blog are not included as separate examples.

Model outputs and similarity scores can vary between runs.
