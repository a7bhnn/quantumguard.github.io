from fastapi import FastAPI, APIRouter, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
import pandas as pd
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List
import uuid
from datetime import datetime
import io

# Import our models and analyzer
from models import (
    StudentData, AnalysisResult, AnalysisRequest, RiskPrediction, 
    AnalysisSummary, AnalyticsData, Intervention
)
from quantum_analyzer import QuantumInspiredAnalyzer


ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app without a prefix
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")


# Create the main app without a prefix
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# Initialize quantum analyzer
quantum_analyzer = QuantumInspiredAnalyzer()

# Define Models (keeping existing ones for compatibility)
class StatusCheck(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    client_name: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class StatusCheckCreate(BaseModel):
    client_name: str

# Add your routes to the router instead of directly to app
@api_router.get("/")
async def root():
    return {"message": "Quantum Guard Analytics API"}

@api_router.post("/status", response_model=StatusCheck)
async def create_status_check(input: StatusCheckCreate):
    status_dict = input.dict()
    status_obj = StatusCheck(**status_dict)
    _ = await db.status_checks.insert_one(status_obj.dict())
    return status_obj

@api_router.get("/status", response_model=List[StatusCheck])
async def get_status_checks():
    status_checks = await db.status_checks.find().to_list(1000)
    return [StatusCheck(**status_check) for status_check in status_checks]

# New Quantum Analytics Endpoints
@api_router.post("/analyze-students", response_model=AnalysisResult)
async def analyze_students(request: AnalysisRequest):
    """
    Analyze student data using quantum-inspired machine learning
    """
    try:
        # Parse student data
        student_data = []
        for row in request.csv_data:
            student = StudentData(**row)
            student_data.append(student)
        
        if len(student_data) == 0:
            raise HTTPException(status_code=400, detail="No valid student data provided")
        
        # Run quantum analysis
        predictions, summary, analytics, interventions = quantum_analyzer.analyze_students(student_data)
        
        # Create analysis result
        analysis_result = AnalysisResult(
            raw_data=student_data,
            summary=summary,
            predictions=predictions,
            analytics=analytics,
            interventions=interventions
        )
        
        # Store in database
        await db.analyses.insert_one(analysis_result.dict())
        
        return analysis_result
    
    except Exception as e:
        logger.error(f"Error in student analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@api_router.get("/analysis/{analysis_id}", response_model=AnalysisResult)
async def get_analysis(analysis_id: str):
    """
    Get specific analysis results by ID
    """
    try:
        analysis = await db.analyses.find_one({"id": analysis_id})
        if analysis is None:
            raise HTTPException(status_code=404, detail="Analysis not found")
        
        return AnalysisResult(**analysis)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving analysis {analysis_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to retrieve analysis")

@api_router.get("/analyses")
async def list_analyses():
    """
    Get list of all analyses with basic info
    """
    try:
        analyses = await db.analyses.find(
            {}, 
            {"id": 1, "timestamp": 1, "summary": 1}
        ).sort("timestamp", -1).to_list(100)
        
        return analyses
    
    except Exception as e:
        logger.error(f"Error listing analyses: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to list analyses")

@api_router.post("/upload-csv")
async def upload_csv_file(file: UploadFile = File(...)):
    """
    Upload and parse CSV file for analysis
    """
    try:
        # Validate file type
        if not file.filename.endswith('.csv'):
            raise HTTPException(status_code=400, detail="File must be a CSV")
        
        # Read CSV content
        content = await file.read()
        df = pd.read_csv(io.StringIO(content.decode('utf-8')))
        
        # Validate required columns
        required_columns = [
            'student_id', 'name', 'study_hours', 'attendance_percentage', 'passed_exam'
        ]
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise HTTPException(
                status_code=400, 
                detail=f"Missing required columns: {missing_columns}"
            )
        
        # Convert to dict format for processing
        csv_data = df.to_dict('records')
        
        # Create analysis request
        request = AnalysisRequest(csv_data=csv_data)
        
        # Run analysis
        return await analyze_students(request)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing CSV upload: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to process CSV: {str(e)}")

# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
