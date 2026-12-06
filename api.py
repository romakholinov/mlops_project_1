import pickle
from contextlib import asynccontextmanager
from pathlib import Path
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel




class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    neighbourhood_cleansed: str
    property_type: str
    room_type: str
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: int | None = None



@asynccontextmanager
async def lifespan(app: FastAPI):
    with Path("/models/model.pkl").open("rb") as file:
        app.state.pipeline = pickle.load(file)
    yield


app = FastAPI(lifespan=lifespan)




@app.post("/predict")
def predict(listing: Listing):
    features = pd.DataFrame([listing.model_dump()])
    price = app.state.pipeline.predict(features)[0]
    return {"prediction": float(price)}
