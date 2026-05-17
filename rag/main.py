from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from rag import init_rag, run_query, run_query_stream

# ── Request / Response models (تحديد شكل البيانات) ───────────────────────────
class AskRequest(BaseModel):
    question:     str
    show_context: bool = False   # اجعلها True إذا كنت تريد رؤية النصوص المسترجعة من الـ CVs

class AskResponse(BaseModel):
    question: str
    answer:   str
    context:  str | None = None  

# ── Lifespan: تشغيل الـ RAG مرة واحدة فقط عند إقلاع السيرفر ──────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    init_rag()          # تهيئة الاتصال بـ Pinecone وتحميل الموديل وحفظهما بالذاكرة
    yield

# ── App Definition ───────────────────────────────────────────────────────────
app = FastAPI(
    title="CV RAG API",
    description="Ask HR questions against a pool of CVs stored in Pinecone.",
    version="1.0.0",
    lifespan=lifespan,
)

# ── Routes (المسارات والروابط) ────────────────────────────────────────────────
@app.get("/health")
def health():
    """فحص سريع للتأكد أن السيرفر يعمل بدون مشاكل"""
    return {"status": "ok"}

@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """إرسال سؤال واستلام الإجابة كاملة كـ JSON"""
    try:
        result = run_query(request.question, request.show_context)
        return AskResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask-stream")
def ask_stream(request: AskRequest):
    """إرسال سؤال واستلام الإجابة تتدفق حرفاً بحرف (مثل الـ Chat)"""
    return StreamingResponse(
        run_query_stream(request.question),
        media_type="text/plain",
    )