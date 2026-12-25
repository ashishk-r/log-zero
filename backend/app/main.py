from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router as api_router
from app.core.config import APP_NAME, APP_VERSION, DATABASE_PATH
from app.db.database import init_db
from app.services.ml_inference import get_ml_service
from app.services.ws_manager import ws_manager


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize SQLite database & create all 10 tables if missing
    init_db()
    print(f"[LogZero] SQLite database ready at: {DATABASE_PATH}", flush=True)
    # Load saved ML models (honest TRAINED / NOT TRAINED / ERROR status)
    ml_service = get_ml_service()
    status = ml_service.get_status()
    print(f"[LogZero] Isolation Forest status: {status['isolation_forest']['status']}", flush=True)
    print(f"[LogZero] XGBoost status:          {status['xgboost']['status']}", flush=True)
    yield


app = FastAPI(
    title=APP_NAME,
    description="Real-time Endpoint Log Monitoring, ML Threat Detection (Isolation Forest + XGBoost), and SQLite-backed SOC Platform.",
    version=APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api/v1")


@app.get("/")
def root():
    return JSONResponse({
        "service": APP_NAME,
        "version": APP_VERSION,
        "docs": "/docs",
        "status": "/api/v1/status",
        "websocket": "/ws/events",
        "note": "Start the React dashboard in frontend/ via `npm run dev` (http://localhost:3000).",
    })


@app.websocket("/ws/events")
async def websocket_events(websocket: WebSocket):
    await ws_manager.connect(websocket)
    try:
        # Send immediate connection ack + current live model status
        await websocket.send_json({
            "type": "connected",
            "models": get_ml_service().get_status(),
        })
        while True:
            # Keep connection alive; ignore client pings gracefully
            await websocket.receive_text()
    except WebSocketDisconnect:
        await ws_manager.disconnect(websocket)
    except Exception:
        await ws_manager.disconnect(websocket)
