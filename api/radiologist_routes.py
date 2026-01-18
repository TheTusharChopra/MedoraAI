"""
Radiologist Review API - Enable supervised learning for federated models
Provides endpoints for radiologists to review, confirm, or correct AI predictions
"""

from fastapi import APIRouter, HTTPException, Depends, Header
from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime
import sqlite3
import os
import logging

logger = logging.getLogger(__name__)
router = APIRouter()

# Database setup
DB_PATH = "labeled_data.db"

def get_db_connection():
    """Create database connection"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_database():
    """Initialize database with necessary tables"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Labeled data table for supervised learning
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS labeled_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            review_id TEXT UNIQUE,
            patient_id TEXT,
            disease_type TEXT NOT NULL,
            image_path TEXT NOT NULL,
            image_hash TEXT,
            ai_prediction TEXT NOT NULL,
            ai_confidence REAL NOT NULL,
            radiologist_label TEXT,
            agrees_with_ai BOOLEAN,
            notes TEXT,
            radiologist_id TEXT,
            status TEXT DEFAULT 'pending',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            reviewed_at TIMESTAMP
        )
    """)
    
    # Audit trail for compliance
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS review_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            review_id TEXT NOT NULL,
            action TEXT NOT NULL,
            radiologist_id TEXT NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            details TEXT
        )
    """)
    
    # Model performance tracking
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS model_performance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            disease_type TEXT NOT NULL,
            date DATE NOT NULL,
            total_predictions INTEGER DEFAULT 0,
            correct_predictions INTEGER DEFAULT 0,
            accuracy REAL,
            avg_confidence REAL,
            UNIQUE(disease_type, date)
        )
    """)
    
    conn.commit()
    conn.close()
    logger.info("Database initialized successfully")

# Initialize on module load
init_database()


class ReviewRequest(BaseModel):
    """Prediction awaiting radiologist review"""
    patient_id: Optional[str] = "Anonymous"
    disease_type: str
    image_path: str
    image_hash: Optional[str]
    ai_prediction: str
    confidence: float


class ReviewSubmission(BaseModel):
    """Radiologist's review submission"""
    review_id: str
    action: str  # 'confirm', 'correct', 'skip'
    radiologist_label: Optional[str]
    notes: Optional[str]
    ai_prediction: str
    confidence: float
    agrees_with_ai: bool


@router.post("/create-review")
async def create_review(request: ReviewRequest):
    """
    Create a new review request from an AI prediction
    This is called after each image analysis to store predictions
    """
    import uuid
    import hashlib
    
    review_id = str(uuid.uuid4())
    
    # Generate image hash if not provided
    if not request.image_hash and os.path.exists(request.image_path):
        with open(request.image_path, 'rb') as f:
            request.image_hash = hashlib.md5(f.read()).hexdigest()
    
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            INSERT INTO labeled_data 
            (review_id, patient_id, disease_type, image_path, image_hash, 
             ai_prediction, ai_confidence, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')
        """, (review_id, request.patient_id, request.disease_type, 
              request.image_path, request.image_hash, 
              request.ai_prediction, request.confidence))
        
        conn.commit()
        
        # Log audit trail
        cursor.execute("""
            INSERT INTO review_audit (review_id, action, radiologist_id, details)
            VALUES (?, 'created', 'system', ?)
        """, (review_id, f"AI predicted: {request.ai_prediction} ({request.confidence:.2%})"))
        conn.commit()
        
        logger.info(f"Created review {review_id} for {request.disease_type}")
        return {
            "success": True,
            "review_id": review_id,
            "message": "Review created successfully"
        }
        
    except Exception as e:
        conn.rollback()
        logger.error(f"Failed to create review: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        conn.close()


@router.get("/pending-reviews")
async def get_pending_reviews(
    disease_type: Optional[str] = None,
    limit: int = 20,
    authorization: Optional[str] = Header(None)
):
    """
    Get pending reviews for radiologist queue
    Prioritize low-confidence predictions (active learning)
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        # Build query with optional filter
        query = """
            SELECT 
                review_id as id,
                patient_id,
                disease_type,
                image_path,
                ai_prediction,
                ai_confidence as confidence,
                created_at as timestamp
            FROM labeled_data
            WHERE status = 'pending'
        """
        params = []
        
        if disease_type:
            query += " AND disease_type = ?"
            params.append(disease_type)
        
        # Active learning: prioritize uncertain predictions
        query += " ORDER BY ai_confidence ASC, created_at ASC LIMIT ?"
        params.append(limit)
        
        cursor.execute(query, params)
        reviews = [dict(row) for row in cursor.fetchall()]
        
        # Convert image paths to URLs
        for review in reviews:
            if review['image_path'].startswith('temp_'):
                review['image_url'] = f"/api/radiologist/image/{review['id']}"
            elif review['image_path'].startswith('uploads/'):
                # Image already in uploads folder
                review['image_url'] = f"/{review['image_path']}"
            else:
                # Legacy path or absolute path
                review['image_url'] = f"/uploads/{os.path.basename(review['image_path'])}"
        
        return {
            "reviews": reviews,
            "count": len(reviews)
        }
        
    except Exception as e:
        logger.error(f"Failed to fetch reviews: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        conn.close()


@router.post("/submit-review")
async def submit_review(
    submission: ReviewSubmission,
    authorization: Optional[str] = Header(None)
):
    """
    Submit radiologist's review of an AI prediction
    This creates ground truth labels for federated learning
    """
    # Extract radiologist ID from token (simplified for now)
    radiologist_id = "radiologist_1"  # TODO: Extract from JWT token
    
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        if submission.action == 'skip':
            # Just mark as skipped, don't create training data
            cursor.execute("""
                UPDATE labeled_data 
                SET status = 'skipped'
                WHERE review_id = ?
            """, (submission.review_id,))
            
        else:  # confirm or correct
            cursor.execute("""
                UPDATE labeled_data 
                SET 
                    radiologist_label = ?,
                    agrees_with_ai = ?,
                    notes = ?,
                    radiologist_id = ?,
                    status = 'reviewed',
                    reviewed_at = ?
                WHERE review_id = ?
            """, (
                submission.radiologist_label,
                submission.agrees_with_ai,
                submission.notes,
                radiologist_id,
                datetime.now(),
                submission.review_id
            ))
        
        conn.commit()
        
        # Log audit trail
        cursor.execute("""
            INSERT INTO review_audit 
            (review_id, action, radiologist_id, details)
            VALUES (?, ?, ?, ?)
        """, (
            submission.review_id,
            submission.action,
            radiologist_id,
            f"Label: {submission.radiologist_label}, Agrees: {submission.agrees_with_ai}"
        ))
        conn.commit()
        
        # Update model performance stats
        if submission.action != 'skip':
            update_model_performance(
                cursor,
                submission.review_id,
                submission.agrees_with_ai
            )
            conn.commit()
        
        # Trigger supervised training with confirmed label
        if submission.action != 'skip' and submission.radiologist_label:
            try:
                import asyncio
                from api.routes import trigger_supervised_training
                
                # Get image data for training
                cursor.execute("""
                    SELECT image_path, disease_type FROM labeled_data 
                    WHERE review_id = ?
                """, (submission.review_id,))
                row = cursor.fetchone()
                
                if row:
                    image_path = row[0]
                    disease_type = row[1]
                    
                    # Load image bytes
                    if os.path.exists(image_path):
                        with open(image_path, 'rb') as f:
                            image_bytes = f.read()
                        
                        # Get model name from disease type
                        import config
                        model_name = config.MODEL_ROUTES.get(disease_type, 'unknown')
                        
                        # Trigger training with CONFIRMED LABEL
                        asyncio.create_task(
                            trigger_supervised_training(
                                review_id=submission.review_id,
                                image_bytes=image_bytes,
                                ground_truth_label=submission.radiologist_label,
                                model_name=model_name,
                                hospital_id=radiologist_id
                            )
                        )
                        logger.info(f"Triggered supervised training with confirmed label: {submission.radiologist_label}")
                    else:
                        logger.warning(f"Image file not found for training: {image_path}")
            except Exception as train_error:
                logger.error(f"Failed to trigger supervised training: {train_error}")
                # Don't fail the review submission if training fails
        
        logger.info(f"Review {submission.review_id} submitted by {radiologist_id}")
        return {
            "success": True,
            "message": "Review submitted successfully",
            "ground_truth_created": submission.action != 'skip',
            "training_triggered": submission.action != 'skip' and submission.radiologist_label is not None
        }
        
    except Exception as e:
        conn.rollback()
        logger.error(f"Failed to submit review: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        conn.close()


def update_model_performance(cursor, review_id: str, correct: bool):
    """Update daily model performance metrics"""
    # Get disease type for this review
    cursor.execute("""
        SELECT disease_type FROM labeled_data WHERE review_id = ?
    """, (review_id,))
    row = cursor.fetchone()
    if not row:
        return
    
    disease_type = row[0]
    today = datetime.now().date()
    
    # Update or insert performance record
    cursor.execute("""
        INSERT INTO model_performance 
        (disease_type, date, total_predictions, correct_predictions)
        VALUES (?, ?, 1, ?)
        ON CONFLICT(disease_type, date) DO UPDATE SET
            total_predictions = total_predictions + 1,
            correct_predictions = correct_predictions + ?
    """, (disease_type, today, 1 if correct else 0, 1 if correct else 0))
    
    # Calculate accuracy
    cursor.execute("""
        UPDATE model_performance
        SET accuracy = CAST(correct_predictions AS REAL) / total_predictions
        WHERE disease_type = ? AND date = ?
    """, (disease_type, today))


@router.get("/training-data")
async def get_training_data(
    disease_type: Optional[str] = None,
    min_confidence: float = 0.0,
    limit: int = 1000
):
    """
    Get labeled data for federated learning training
    Returns only reviewed cases with ground truth labels
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        query = """
            SELECT 
                image_path,
                image_hash,
                disease_type,
                radiologist_label as ground_truth,
                ai_prediction,
                ai_confidence,
                agrees_with_ai,
                reviewed_at
            FROM labeled_data
            WHERE status = 'reviewed' 
                AND radiologist_label IS NOT NULL
        """
        params = []
        
        if disease_type:
            query += " AND disease_type = ?"
            params.append(disease_type)
        
        if min_confidence > 0:
            query += " AND ai_confidence >= ?"
            params.append(min_confidence)
        
        query += " ORDER BY reviewed_at DESC LIMIT ?"
        params.append(limit)
        
        cursor.execute(query, params)
        training_data = [dict(row) for row in cursor.fetchall()]
        
        return {
            "training_samples": len(training_data),
            "data": training_data
        }
        
    except Exception as e:
        logger.error(f"Failed to fetch training data: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        conn.close()


@router.get("/stats")
async def get_stats(disease_type: Optional[str] = None):
    """
    Get statistics about labeled data and model performance
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        # Overall stats
        cursor.execute("""
            SELECT 
                COUNT(*) as total,
                SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) as pending,
                SUM(CASE WHEN status = 'reviewed' THEN 1 ELSE 0 END) as reviewed,
                SUM(CASE WHEN agrees_with_ai = 1 THEN 1 ELSE 0 END) as agreed,
                AVG(ai_confidence) as avg_confidence
            FROM labeled_data
        """ + (" WHERE disease_type = ?" if disease_type else ""))
        
        params = [disease_type] if disease_type else []
        row = cursor.fetchone()
        
        total = row['total']
        pending = row['pending']
        reviewed = row['reviewed']
        agreed = row['agreed'] or 0
        avg_confidence = row['avg_confidence'] or 0
        
        # Calculate rates
        agreement_rate = (agreed / reviewed * 100) if reviewed > 0 else 0
        ai_accuracy = agreement_rate  # Same as agreement rate
        
        # Count reviewed today (last 24 hours)
        cursor.execute("""
            SELECT COUNT(*) as reviewed_today
            FROM labeled_data
            WHERE status = 'reviewed' 
            AND reviewed_at >= datetime('now', '-1 day')
        """)
        reviewed_today = cursor.fetchone()['reviewed_today']
        
        return {
            "pending_reviews": pending,
            "reviewed_today": reviewed_today,
            "total_reviewed": reviewed,
            "ai_accuracy": round(ai_accuracy, 1),
            "agreement_rate": round(agreement_rate, 1),
            "avg_confidence": round(avg_confidence * 100, 1) if avg_confidence else 0
        }
        
    except Exception as e:
        logger.error(f"Failed to get stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        conn.close()


@router.get("/audit-trail/{review_id}")
async def get_audit_trail(review_id: str):
    """
    Get complete audit trail for a specific review (HIPAA compliance)
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            SELECT 
                action,
                radiologist_id,
                timestamp,
                details
            FROM review_audit
            WHERE review_id = ?
            ORDER BY timestamp ASC
        """, (review_id,))
        
        trail = [dict(row) for row in cursor.fetchall()]
        
        return {
            "review_id": review_id,
            "audit_trail": trail
        }
        
    except Exception as e:
        logger.error(f"Failed to get audit trail: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        conn.close()
