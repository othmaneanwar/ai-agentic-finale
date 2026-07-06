"""The 20 evaluation questions required by the module assessment.

SIMPLE_QUESTIONS: single-fact lookups, answerable from one movie record.
COMPLEX_QUESTIONS: multi-hop, comparison, recommendation, or memory-dependent
questions that require reasoning across several records (and, for a couple of
them, recalling a preference stated earlier in the same conversation).

`expected_movies` is the gold set of titles a good retrieval should surface;
evaluate.py uses it as an automatic proxy for "pertinence des documents
recuperes" (it checks whether these titles appear in the retrieved text).
"""

SIMPLE_QUESTIONS = [
    {"id": "S1", "question": "Who directed The Matrix?", "expected_movies": ["The Matrix"]},
    {"id": "S2", "question": "What year was Interstellar released?", "expected_movies": ["Interstellar"]},
    {"id": "S3", "question": "Who stars in The Godfather?", "expected_movies": ["The Godfather"]},
    {"id": "S4", "question": "What genre is Get Out?", "expected_movies": ["Get Out"]},
    {"id": "S5", "question": "What is the rating of Parasite?", "expected_movies": ["Parasite"]},
    {"id": "S6", "question": "Who directed Spirited Away?", "expected_movies": ["Spirited Away"]},
    {
        "id": "S7",
        "question": "List all the animation movies in your database.",
        "expected_movies": ["The Lion King", "Toy Story", "Spirited Away", "Coco"],
    },
    {"id": "S8", "question": "What is Whiplash about?", "expected_movies": ["Whiplash"]},
    {
        "id": "S9",
        "question": "Who plays the lead role in The Silence of the Lambs?",
        "expected_movies": ["The Silence of the Lambs"],
    },
    {"id": "S10", "question": "What year did Titanic come out?", "expected_movies": ["Titanic"]},
]

COMPLEX_QUESTIONS = [
    {
        "id": "C1",
        "question": "I love sci-fi movies, especially Inception and Interstellar -- what other movie would you recommend and why?",
        "expected_movies": ["Inception", "Interstellar", "The Matrix"],
    },
    {
        "id": "C2",
        "question": "Recommend a movie similar to The Godfather for someone who enjoys crime dramas but wants dark comedy instead of pure drama.",
        "expected_movies": ["The Godfather", "Pulp Fiction"],
    },
    {
        "id": "C3",
        "question": "I really dislike horror movies, please remember that. Now suggest a thriller I might still enjoy.",
        "expected_movies": ["Parasite", "The Silence of the Lambs"],
    },
    {
        "id": "C4",
        "question": "Which movies in your database explore themes of sacrifice, and who directed the one set during World War II?",
        "expected_movies": ["Saving Private Ryan", "Interstellar", "Mad Max: Fury Road"],
    },
    {
        "id": "C5",
        "question": "Compare the themes of Parasite and Get Out, and tell me what they have in common.",
        "expected_movies": ["Parasite", "Get Out"],
    },
    {
        "id": "C6",
        "question": "I'm in the mood for something with music and ambition. What do you have, and how do the two options differ in tone?",
        "expected_movies": ["Whiplash", "La La Land"],
    },
    {
        "id": "C7",
        "question": "What's a good animated movie for a family who just watched Coco and loved its theme of family and memory?",
        "expected_movies": ["Coco", "The Lion King"],
    },
    {
        "id": "C8",
        "question": "Both Nolan and Chazelle directed movies in your database. Name one film from each and compare their genres.",
        "expected_movies": ["Interstellar", "La La Land"],
    },
    {
        "id": "C9",
        "question": "I told you earlier I love sci-fi movies. Given that, should I watch Mad Max: Fury Road or The Shining, and why?",
        "expected_movies": ["Mad Max: Fury Road", "The Shining"],
    },
    {
        "id": "C10",
        "question": "Which movie from the 1990s in your database has the highest rating, and what is it about?",
        "expected_movies": ["The Shawshank Redemption"],
    },
]
