from fastapi import FastAPI , HTTPException , Depends
from pydantic import BaseModel
import os
from dotenv import load_dotenv
from google import genai
from sqlmodel import SQLModel, Field, Session, create_engine, select
import jwt
from qdrant_client import QdrantClient , models 
from datetime import datetime, timedelta, timezone
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pwdlib import PasswordHash
import cohere

app = FastAPI()

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

fake_items_db = [{"item_name": "Foo"}, {"item_name": "Bar"}, {"item_name": "Baz"}]

load_dotenv()
client = genai.Client()  # automatically reads GEMINI_API_KEY
#qdrant = QdrantClient(url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"))
qdrant = QdrantClient(path="./qdrant_data")
co = cohere.ClientV2(os.getenv("COHERE_API_KEY"))

class Message(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    role: str
    text: str
    user_id: int | None = Field(default=None, foreign_key="user.id")

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

class User(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    username: str
    hashed_password: str

engine = create_engine(os.getenv("DATABASE_URL"))

password_hash = PasswordHash.recommended()
SECRET_KEY = os.getenv("SECRET_KEY")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60

class SignupRequest(BaseModel):
    username: str
    password: str

@app.post("/signup")
def signup(data: SignupRequest):
    with Session(engine) as session:
        existing = session.exec(select(User).where(User.username == data.username)).first()
        if existing:
            raise HTTPException(status_code=400, detail="Username already taken")
        new_user = User(username=data.username, hashed_password=password_hash.hash(data.password))
        session.add(new_user)
        session.commit()
        return {"message": "Account created"}

@app.post("/token")
def login(form_data: OAuth2PasswordRequestForm = Depends()):
    with Session(engine) as session:
        user = session.exec(select(User).where(User.username == form_data.username)).first()
        if not user or not password_hash.verify(form_data.password, user.hashed_password):
            raise HTTPException(status_code=401, detail="Incorrect username or password")
        expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
        token = jwt.encode({"sub": user.username, "exp": expire}, SECRET_KEY, algorithm=ALGORITHM)
        return {"access_token": token, "token_type": "bearer"}

def get_current_user(token: str = Depends(oauth2_scheme)):
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")
    with Session(engine) as session:
        user = session.exec(select(User).where(User.username == username)).first()
        if not user:
            raise HTTPException(status_code=401, detail="User not found")
        return user

@app.get("/me")
def read_me(current_user: User = Depends(get_current_user)):
    return {"username": current_user.username}

SQLModel.metadata.create_all(engine)

class ChatRequest(BaseModel):
    message: str
    topic: str | None = None

@app.post("/chat")
def chat(request: ChatRequest, current_user: User = Depends(get_current_user)):
    # 1. Turn the user's question into a vector
    query_result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=request.message,
        config={"output_dimensionality": 768, "task_type": "RETRIEVAL_QUERY"},
    )
    query_vector = query_result.embeddings[0].values

    # 2. Search Qdrant for the most relevant stored documents
    search_results = qdrant.query_points(
        collection_name="interview_knowledge",
        query=query_vector,
        limit=3,
        query_filter=models.Filter(
            must=[models.FieldCondition(key="topic", match=models.MatchValue(value=request.topic))]
        ) if request.topic else None,
    )
    retrieved_texts = [point.payload["text"] for point in search_results.points]

    rerank_response = co.rerank(
        model="rerank-v3.5",
        query=request.message,
        documents=retrieved_texts,
        top_n=2,
    )
    reranked_texts = [retrieved_texts[r.index] for r in rerank_response.results]
    context = "\n\n".join(reranked_texts)

    # 3. Build a prompt that includes that retrieved context
    prompt = f"""Use the following reference material to help answer the question. If the material isn't relevant, just answer normally using your own knowledge.

When explaining a concept or approach, structure your answer as clear numbered steps where it makes sense to do so.

Reference material:
{context}

Question: {request.message}"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )
    reply_text = response.text

    with Session(engine) as session:
        session.add(Message(role="user", text=request.message, user_id=current_user.id))
        session.add(Message(role="ai", text=reply_text, user_id=current_user.id))
        session.commit()

    return {"reply": reply_text, "sources": reranked_texts}

@app.get("/messages")
def get_messages(current_user: User = Depends(get_current_user)):
    with Session(engine) as session:
        return session.exec(select(Message).where(Message.user_id == current_user.id)).all()

class Item(BaseModel):
    name: str
    description: str | None = None
    price: float
    tax: float | None = None

@app.put("/items/{item_id}")
def update_item(item_id: int, item: Item):
    return {"item_id": item_id, **item.model_dump()}


@app.post("/items/" , status_code = 201)
def create_item(item: Item):
    return item

@app.get("/items/")
def read_items(skip: int = 0, limit: int = 10):
    return fake_items_db[skip : skip + limit]

@app.get("/")
async def root():
    return {"message": "Hello World"}


@app.get("/items/{item_id}")
def read_item(item_id: int):
    if item_id < 0 or item_id >= len(fake_items_db):
        raise HTTPException(status_code=404, detail="Item not found")
    return fake_items_db[item_id]