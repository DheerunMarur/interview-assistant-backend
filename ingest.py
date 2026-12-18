import os
from dotenv import load_dotenv
from google import genai
from qdrant_client import QdrantClient, models

load_dotenv()
genai_client = genai.Client()
#qdrant = QdrantClient(url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"))
qdrant = QdrantClient(path="./qdrant_data")

if not qdrant.collection_exists("interview_knowledge"):
    qdrant.create_collection(
        collection_name="interview_knowledge",
        vectors_config=models.VectorParams(size=768, distance=models.Distance.COSINE),
    )
    
docs = [
    {"text": "Two Pointers: a technique where you use two index variables moving through a sequence (often from opposite ends, or both forward at different speeds) to solve problems in O(n) instead of O(n^2). Common for sorted arrays, palindrome checks, and pair-sum problems.", "topic": "arrays", "difficulty": "easy"},
    {"text": "Sliding Window: a technique for problems involving contiguous subarrays or substrings. You maintain a 'window' of elements and expand/shrink it as you scan through the data once, avoiding recomputation. Common for longest substring and subarray sum problems.", "topic": "arrays", "difficulty": "medium"},
    {"text": "Binary Search: a divide-and-conquer technique for sorted data, repeatedly halving the search space. Runs in O(log n). Beyond plain search, it's used in 'search on the answer' problems where you binary search over possible answer values.", "topic": "searching", "difficulty": "easy"},
    {"text": "Dynamic Programming: solving a problem by breaking it into overlapping subproblems and storing (memoizing) results to avoid recomputation. Look for problems where a brute-force recursive solution recomputes the same subproblem many times.", "topic": "dp", "difficulty": "hard"},
    {"text": "Graph Traversal - BFS vs DFS: BFS (queue-based) explores level by level, good for shortest-path-in-unweighted-graph problems. DFS (stack/recursion-based) explores as deep as possible first, good for connectivity, cycle detection, and backtracking problems.", "topic": "graphs", "difficulty": "medium"},
    {"text": "Hash Maps: provide O(1) average lookup/insert, making them ideal for counting frequencies, detecting duplicates, or pairing values (like the classic Two Sum problem) without nested loops.", "topic": "arrays", "difficulty": "easy"},
    {"text": "Linked Lists: a chain of nodes where each points to the next. Common interview patterns include reversing a list, detecting cycles (Floyd's algorithm / 'tortoise and hare'), and merging sorted lists.", "topic": "linked-lists", "difficulty": "medium"},
    {"text": "Time Complexity Basics: Big-O describes how runtime grows with input size. O(1) constant, O(log n) logarithmic, O(n) linear, O(n log n) typical for good sorting, O(n^2) nested loops, O(2^n) exponential brute force on subsets.", "topic": "fundamentals", "difficulty": "easy"},
]

points = []
for i, doc in enumerate(docs):
    result = genai_client.models.embed_content(
        model="gemini-embedding-001",
        contents=doc["text"],
        config={"output_dimensionality": 768, "task_type": "RETRIEVAL_DOCUMENT"},
    )
    vector = result.embeddings[0].values
    points.append(models.PointStruct(
        id=i,
        vector=vector,
        payload={"text": doc["text"], "topic": doc["topic"], "difficulty": doc["difficulty"]},
    ))

qdrant.upsert(collection_name="interview_knowledge", points=points)

qdrant.create_payload_index(
    collection_name="interview_knowledge",
    field_name="topic",
    field_schema="keyword",
)
qdrant.create_payload_index(
    collection_name="interview_knowledge",
    field_name="difficulty",
    field_schema="keyword",
)

print(f"Uploaded {len(points)} documents")
print(qdrant.count(collection_name="interview_knowledge"))
qdrant.close()