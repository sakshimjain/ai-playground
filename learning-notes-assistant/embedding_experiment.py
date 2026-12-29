"""Helpers for ranking notes by their embedding similarity to a question."""

import math


def cosine_similarity(first, second):
    """Compare the direction of two equal-length, nonzero vectors."""
    if not first or len(first) != len(second):
        raise ValueError("Vectors must be nonempty and have the same length.")
    dot_product = sum(a * b for a, b in zip(first, second))
    first_length = math.sqrt(sum(a * a for a in first))
    second_length = math.sqrt(sum(b * b for b in second))
    if first_length == 0 or second_length == 0:
        raise ValueError("Cannot compare a zero-length vector.")
    return dot_product / (first_length * second_length)


def rank_notes(client, question, notes, model="text-embedding-3-small"):
    """Return (title, similarity) pairs ordered from highest score to lowest."""
    if not notes:
        return []

    # Embed the question and notes using the same model.
    texts = [question] + [f"{title}: {note}" for title, note in notes.items()]
    response = client.embeddings.create(model=model, input=texts)
    vectors = [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
    if len(vectors) != len(texts):
        raise ValueError("The embedding response did not contain all requested vectors.")

    question_vector = vectors[0]
    scores = [
        (title, cosine_similarity(question_vector, vector))
        for title, vector in zip(notes, vectors[1:])
    ]
    return sorted(scores, key=lambda item: item[1], reverse=True)
