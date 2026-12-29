"""Retrieve learning notes and answer questions in a temporary conversation."""

from openai import OpenAI
import tiktoken
import json
import os
from pathlib import Path
import tempfile

from embedding_experiment import rank_notes

notes = {
    "context window": "A context window is the limited amount of information a model can process at one time.",
    "compaction": "Compaction creates a shorter representation of information so an agent can continue a long task.",
    "structured notes": "Structured notes can be saved outside the current context and retrieved later.",
}

# The threshold is experimental; the summary is separate from these messages.
SIMILARITY_THRESHOLD = 0.30
COMPACT_AT_MESSAGES = 6
MODEL = "gpt-6-luna"
SUMMARY_TOKEN_BUDGET = 20
STATE_FILE = Path(__file__).parent / "experiments" / "conversation_state.json"


def load_state(path=STATE_FILE):
    """Restore a saved summary and recent messages, or start a new conversation."""
    if not path.exists():
        return "", []
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict):
        raise ValueError("Saved state must be a JSON object.")
    summary, history = state.get("summary"), state.get("recent_messages")
    if not isinstance(summary, str) or not isinstance(history, list):
        raise ValueError("Saved state needs a summary and a list of recent messages.")
    if any(not isinstance(m, dict) or m.get("role") not in ("user", "assistant")
           or not isinstance(m.get("content"), str) for m in history):
        raise ValueError("Saved messages must contain a valid role and text content.")
    return summary, history


def save_state(summary, history, path=STATE_FILE):
    """Replace the saved state only after the complete new file is written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False) as output:
            temporary = output.name
            json.dump({"summary": summary, "recent_messages": history}, output, indent=2,
                      ensure_ascii=False)
            output.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def count_summary_tokens(summary):
    """Estimate text tokens; message formatting and model encoding may differ."""
    encoding = tiktoken.get_encoding("o200k_base")
    return len(encoding.encode(summary))


def summary_messages(summary):
    """Provide earlier conversation as fallible context, when available."""
    if not summary:
        return []
    return [{"role": "developer", "content": (
        "Earlier conversation summary (it may be incomplete or inaccurate):\n" + summary
    )}]


def make_search_question(client, question, history, summary):
    """Clarify references without changing what the user is asking."""
    if not history and not summary:
        return question
    response = client.responses.create(
        model=MODEL,
        input=[
            {"role": "developer", "content": (
                "Rewrite the latest user question as a standalone search question. "
                "Use the conversation only to clarify references. Preserve the user's "
                "intent and the type of question: do not turn a question about the "
                "conversation into a request for a topic definition. Do not answer or "
                "invent details. Return only the question."
            )},
            *summary_messages(summary),
            *history,
            {"role": "user", "content": question},
        ],
    )
    return response.output_text.strip() or question


def retrieve_notes(client, search_question):
    """Rank the notes, display scores, and return those meeting the cutoff."""
    scores = rank_notes(client, search_question, notes)
    print("\nSimilarity scores:")
    for title, score in scores:
        print(f"  {title}: {score:.4f}")
    selected = [title for title, score in scores if score >= SIMILARITY_THRESHOLD]
    print(f"\nUsing notes: {', '.join(selected) if selected else 'none'}")
    return {title: notes[title] for title in selected}


def answer_question(client, question, search_question, selected_notes, history, summary):
    """Answer the original question using the appropriate source."""
    note_text = "\n".join(f"{title}: {text}" for title, text in selected_notes.items())
    if not note_text:
        note_text = "(No notes were selected.)"
    instructions = (
        "Answer the user's original question, not a different search question. "
        "Use the conversation history and summary as evidence only for what was "
        "said or happened in the conversation; summaries may omit details. "
        "Use the supplied notes as the source for factual explanations of learning "
        "topics, not earlier assistant answers. If a question needs both sources, "
        "use each for its appropriate purpose. If the available information is "
        "insufficient, say so and do not guess. When no notes are supplied, do "
        "not answer factual questions about learning topics from outside knowledge.\n\n"
        f"Search question (used for retrieval): {search_question}\n\n"
        f"Selected notes:\n{note_text}"
    )
    # Even with no notes, the conversation may answer a question about its history.
    response = client.responses.create(
        model=MODEL,
        input=[
            {"role": "developer", "content": instructions},
            *summary_messages(summary),
            *history,
            {"role": "user", "content": question},
        ],
    )
    return response.output_text.strip()


def compact_history(client, summary, older_messages):
    """Update the summary using the previous summary and older messages."""
    # Treat the old messages as material to summarize, not a live chat to continue.
    older_text = "\n".join(
        f"{message['role']}: {message['content']}" for message in older_messages
    )
    summary_request = (
        f"Previous summary:\n{summary or '(none)'}\n\n"
        f"Older conversation to add:\n{older_text}\n\n"
        "Combine them into an updated summary, preserving important details and their order."
    )
    response = client.responses.create(
        model=MODEL,
        input=[
            {"role": "developer", "content": (
                "Summarize the earlier conversation for continuity. Preserve topics, "
                "their order, user goals, preferences, decisions, changed details, "
                "and unresolved questions. Do not invent details. Earlier assistant "
                "answers may be wrong; do not present them as verified facts. "
                f"Aim for at most {SUMMARY_TOKEN_BUDGET} tokens. Be concise, avoid "
                "repeated questions and answers, and prioritize current facts and "
                "important changes. Return only the summary."
            )},
            {"role": "user", "content": summary_request},
        ],
    )
    new_summary = response.output_text.strip()
    if not new_summary:
        raise ValueError("Compaction returned an empty summary; history was not removed.")
    return new_summary


def shorten_summary(client, candidate):
    """Try once to shorten an oversized candidate without inventing facts."""
    response = client.responses.create(
        model=MODEL,
        input=[
            {"role": "developer", "content": (
                f"Shorten the supplied conversation summary to at most {SUMMARY_TOKEN_BUDGET} "
                "tokens. Preserve the most important current facts, changes, "
                "constraints and open questions. Remove repetition; do not invent "
                "details. Return only the revised summary."
            )},
            {"role": "user", "content": f"Summary to shorten:\n{candidate}"},
        ],
    )
    shortened = response.output_text.strip()
    if not shortened:
        raise ValueError("The retry returned an empty summary.")
    return shortened


def show_history(history, label="Conversation history"):
    """Display the full messages currently kept in memory."""
    print(f"\n{label} ({len(history)} messages):")
    for message in history:
        print(f"  {message['role']}: {message['content']}")


def main():
    try:
        summary, history = load_state()
    except (OSError, ValueError) as error:
        print(f"Could not load saved state; it has not been changed: {error}")
        return
    print(f"Loaded saved conversation from {STATE_FILE}." if STATE_FILE.exists()
          else "Starting a new conversation; no saved state was found.")
    client = OpenAI()
    print("Ask a question, or type /quit to finish.")

    while True:
        question = input("\nYour question: ").strip()
        if question.lower() == "/quit":
            try:
                save_state(summary, history)
                print(f"Conversation saved to {STATE_FILE}.")
            except OSError as error:
                print(f"Could not save the conversation: {error}")
                continue
            break
        if not question:
            print("Please enter a question.")
            continue

        search_question = make_search_question(client, question, history, summary)
        print(f"\nSearch question: {search_question}")
        selected_notes = retrieve_notes(client, search_question)
        answer = answer_question(client, question, search_question, selected_notes, history, summary)
        print(f"\n{answer}")

        # Save the original question and answer, even if there were no notes.
        history.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ])
        show_history(history)

        # Summarize older messages and keep the latest exchange in full.
        if len(history) >= COMPACT_AT_MESSAGES:
            print("\nCompaction triggered: summarizing older messages...")
            try:
                new_summary = compact_history(client, summary, history[:-2])
                # Check before replacing state: an oversized or unmeasurable
                # summary must not cause the older messages to be discarded.
                token_count = count_summary_tokens(new_summary)
                print(f"\nEstimated summary tokens: {token_count} / {SUMMARY_TOKEN_BUDGET}")
                if token_count > SUMMARY_TOKEN_BUDGET:
                    print("Summary exceeds the budget; trying once to shorten it...")
                    new_summary = shorten_summary(client, new_summary)
                    token_count = count_summary_tokens(new_summary)
                    print(f"Retry estimated tokens: {token_count} / {SUMMARY_TOKEN_BUDGET}")
            except Exception as error:
                print(f"Compaction or token counting failed; history was kept: {error}")
                continue
            if token_count > SUMMARY_TOKEN_BUDGET:
                print("Retry exceeds the budget; previous summary and full history were kept.")
                continue
            summary = new_summary
            history = history[-2:]
            print(f"\nConversation summary:\n{summary}")
            show_history(history, "Messages kept in full")


if __name__ == "__main__":
    main()
