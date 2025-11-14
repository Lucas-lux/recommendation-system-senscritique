from fastapi import FastAPI, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Union
import pandas as pd
import matching_semantique as matching

app = FastAPI(
    title="SensCritique Recommendation API",
    description="API for semantic review matching and recommendations",
    version="1.0.0"
)

# CORS middleware to allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RecommendationRequest(BaseModel):
    query: str = Field(..., description="User query text (review content or description)")
    film: str = Field(..., description="Film slug (e.g., 'fightclub', 'interstellar')")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of recommendations to return")
    threshold: float = Field(default=0.35, ge=0.0, le=1.0, description="Minimum cosine similarity threshold")


class RecommendationItem(BaseModel):
    id: int
    film_slug: str
    score_total: float
    score_cos: float
    score_sentiment: float
    score_rating: Optional[float] = None
    rating: Optional[float] = None
    review_title: str
    review_content: str
    username: Optional[str] = None


class RecommendationResponse(BaseModel):
    query: str
    film: str
    query_sentiment: str
    recommendations: List[RecommendationItem]
    total_found: int


class ReviewIdRequest(BaseModel):
    review_id: int = Field(..., description="ID of the reference review")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of recommendations to return")
    threshold: float = Field(default=0.35, ge=0.0, le=1.0, description="Minimum cosine similarity threshold")


@app.get("/")
async def root():
    return {
        "message": "SensCritique Recommendation API",
        "version": "1.0.0",
        "endpoints": {
            "/recommend": "POST - Get recommendations based on a text query (JSON)",
            "/recommend-form": "POST - Get recommendations based on a text query (form-data)",
            "/recommend-from-review/{review_id}": "GET - Get recommendations based on a review ID",
            "/health": "GET - Health check",
            "/films": "GET - List available films"
        }
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "recommendation-api"}


@app.get("/films")
async def list_films():
    """List all available films in the database."""
    return {
        "films": list(matching.DATA_FILES.keys()),
        "total": len(matching.DATA_FILES)
    }


@app.get("/reviews/{film_slug}")
async def get_reviews(film_slug: str, limit: int = 100):
    """Get all reviews for a specific film."""
    try:
        df = matching._load_dataframe(film_slug)
        reviews = df.head(limit).to_dict(orient="records")
        return {
            "film": film_slug,
            "total": len(df),
            "reviews": reviews
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Preprocessed data not found. Please run pretraitement_critiques.py first. {str(e)}"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


def _process_recommendations(
    query_text: str,
    film_slug: str,
    top_k_value: int,
    threshold_value: float
) -> RecommendationResponse:
    """Helper function to process recommendations."""
    # Analyze query sentiment
    query_sentiment = matching._analyze_sentiment(query_text)
    
    # Find similar reviews
    recommendations_df = matching.find_similar_reviews(
        text=query_text,
        film=film_slug,
        top_k=top_k_value,
        threshold=threshold_value
    )
    
    if recommendations_df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No recommendations found for film '{film_slug}' with the given query."
        )
    
    # Convert DataFrame to list of RecommendationItem
    recommendations = []
    for _, row in recommendations_df.iterrows():
        item = RecommendationItem(
            id=int(row.get("id", 0)),
            film_slug=str(row.get("film_slug", film_slug)),
            score_total=float(row.get("score_total", 0.0)),
            score_cos=float(row.get("score_cos", 0.0)),
            score_sentiment=float(row.get("score_sentiment", 0.0)),
            score_rating=float(row.get("score_rating", 0.0)) if "score_rating" in row else None,
            rating=float(row.get("rating", 0.0)) if pd.notna(row.get("rating")) else None,
            review_title=str(row.get("review_title", "Sans titre")),
            review_content=str(row.get("review_content", "")),
            username=str(row.get("username", "")) if pd.notna(row.get("username")) else None
        )
        recommendations.append(item)
    
    return RecommendationResponse(
        query=query_text,
        film=film_slug,
        query_sentiment=query_sentiment,
        recommendations=recommendations,
        total_found=len(recommendations)
    )


@app.post("/recommend", response_model=RecommendationResponse)
async def get_recommendations(request: RecommendationRequest):
    """
    Get similar reviews based on a text query (JSON format).
    
    This endpoint:
    1. Encodes the user query into an embedding
    2. Performs cosine similarity search in the vector database
    3. Analyzes sentiment and incorporates it into the final score
    4. Filters by rating to match query sentiment
    5. Returns the top-k most relevant reviews
    """
    try:
        return _process_recommendations(
            query_text=request.query,
            film_slug=request.film,
            top_k_value=request.top_k,
            threshold_value=request.threshold
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Preprocessed data not found. Please run pretraitement_critiques.py first. {str(e)}"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/recommend-form", response_model=RecommendationResponse)
async def get_recommendations_form(
    query: str = Form(..., description="User query text (review content or description)"),
    film: str = Form(..., description="Film slug (e.g., 'fightclub', 'interstellar')"),
    top_k: int = Form(5, ge=1, le=20, description="Number of recommendations to return"),
    threshold: float = Form(0.35, ge=0.0, le=1.0, description="Minimum cosine similarity threshold")
):
    """
    Get similar reviews based on a text query (form-data format).
    
    This endpoint accepts multipart/form-data and:
    1. Encodes the user query into an embedding
    2. Performs cosine similarity search in the vector database
    3. Analyzes sentiment and incorporates it into the final score
    4. Filters by rating to match query sentiment
    5. Returns the top-k most relevant reviews
    """
    try:
        return _process_recommendations(
            query_text=query,
            film_slug=film,
            top_k_value=top_k,
            threshold_value=threshold
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Preprocessed data not found. Please run pretraitement_critiques.py first. {str(e)}"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/recommend-from-review/{review_id}", response_model=RecommendationResponse)
async def get_recommendations_from_review(
    review_id: int,
    top_k: int = 5,
    threshold: float = 0.35
):
    """
    Get similar reviews based on an existing review ID.
    
    This endpoint finds the reference review by ID, then recommends similar reviews
    from the same film's database.
    """
    try:
        # Find recommendations based on review ID
        recommendations_df = matching.match_from_review_id(
            review_id=review_id,
            top_k=top_k,
            threshold=threshold
        )
        
        if recommendations_df.empty:
            raise HTTPException(
                status_code=404,
                detail=f"No recommendations found for review ID {review_id}."
            )
        
        # Get the reference review to extract query text
        film_slug = None
        reference_text = ""
        for slug in matching.DATA_FILES:
            df = matching._load_dataframe(slug)
            if review_id in df["id"].values:
                film_slug = slug
                ref_review = df.loc[df["id"] == review_id].iloc[0]
                reference_text = str(ref_review.get("review_content_clean", ""))
                break
        
        if not film_slug:
            raise HTTPException(
                status_code=404,
                detail=f"Review with ID {review_id} not found in any database."
            )
        
        query_sentiment = matching._analyze_sentiment(reference_text)
        
        # Convert DataFrame to list of RecommendationItem
        recommendations = []
        for _, row in recommendations_df.iterrows():
            item = RecommendationItem(
                id=int(row.get("id", 0)),
                film_slug=str(row.get("film_slug", film_slug)),
                score_total=float(row.get("score_total", 0.0)),
                score_cos=float(row.get("score_cos", 0.0)),
                score_sentiment=float(row.get("score_sentiment", 0.0)),
                score_rating=float(row.get("score_rating", 0.0)) if "score_rating" in row else None,
                rating=float(row.get("rating", 0.0)) if pd.notna(row.get("rating")) else None,
                review_title=str(row.get("review_title", "Sans titre")),
                review_content=str(row.get("review_content", "")),
                username=str(row.get("username", "")) if pd.notna(row.get("username")) else None
            )
            recommendations.append(item)
        
        return RecommendationResponse(
            query=reference_text[:200] + "..." if len(reference_text) > 200 else reference_text,
            film=film_slug,
            query_sentiment=query_sentiment,
            recommendations=recommendations,
            total_found=len(recommendations)
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Preprocessed data not found. Please run pretraitement_critiques.py first. {str(e)}"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    import pandas as pd
    
    uvicorn.run(app, host="0.0.0.0", port=8000)

