from fastapi import APIRouter
from app.api.routes import dataset, training, prediction

api_router = APIRouter()
api_router.include_router(dataset.router)
api_router.include_router(training.router)
api_router.include_router(prediction.router)

__all__ = ["api_router"]
