"""
Federated Learning Storage System
Manages training data, model weights, and metrics
"""
import json
import sqlite3
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import logging
import pickle
import torch
from collections import OrderedDict

logger = logging.getLogger(__name__)


class FederatedStorage:
    """
    Thread-safe storage for federated learning data
    Uses SQLite for metrics and filesystem for model weights
    """
    
    def __init__(self, storage_dir: Path):
        """
        Initialize federated storage
        
        Args:
            storage_dir: Directory for storing federated learning data
        """
        self.storage_dir = storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        
        # Database path
        self.db_path = storage_dir / "federated.db"
        
        # Model weights directory
        self.weights_dir = storage_dir / "model_weights"
        self.weights_dir.mkdir(exist_ok=True)
        
        # Gradients directory
        self.gradients_dir = storage_dir / "gradients"
        self.gradients_dir.mkdir(exist_ok=True)
        
        # Thread lock for database operations
        self.lock = threading.Lock()
        
        # Initialize database
        self._init_database()
        
        logger.info(f"Federated storage initialized at {storage_dir}")
    
    def _init_database(self):
        """Create database tables if they don't exist"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Training rounds table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS training_rounds (
                    round_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    participating_hospitals INTEGER DEFAULT 0,
                    global_accuracy REAL DEFAULT 0.0,
                    global_loss REAL DEFAULT 0.0,
                    epsilon_spent REAL DEFAULT 0.0,
                    status TEXT DEFAULT 'in_progress'
                )
            """)
            
            # Hospital contributions table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS hospital_contributions (
                    contribution_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    round_id INTEGER,
                    hospital_id TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    sample_count INTEGER DEFAULT 1,
                    local_accuracy REAL DEFAULT 0.0,
                    gradient_norm REAL DEFAULT 0.0,
                    epsilon_used REAL DEFAULT 0.0,
                    FOREIGN KEY (round_id) REFERENCES training_rounds(round_id)
                )
            """)
            
            # Model metrics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS model_metrics (
                    metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    accuracy REAL DEFAULT 0.0,
                    precision_val REAL DEFAULT 0.0,
                    recall_val REAL DEFAULT 0.0,
                    f1_score REAL DEFAULT 0.0,
                    total_inferences INTEGER DEFAULT 0
                )
            """)
            
            # Hospital statistics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS hospital_stats (
                    hospital_id TEXT PRIMARY KEY,
                    total_contributions INTEGER DEFAULT 0,
                    total_inferences INTEGER DEFAULT 0,
                    last_contribution TIMESTAMP,
                    epsilon_budget_used REAL DEFAULT 0.0,
                    status TEXT DEFAULT 'active'
                )
            """)
            
            conn.commit()
            logger.info("Database tables initialized")
    
    def add_contribution(
        self,
        hospital_id: str,
        model_name: str,
        gradient_norm: float = 0.0,
        epsilon_used: float = 0.0
    ) -> int:
        """
        Record a hospital contribution
        
        Args:
            hospital_id: Hospital identifier
            model_name: Model being trained
            gradient_norm: L2 norm of gradients
            epsilon_used: Privacy budget consumed
            
        Returns:
            contribution_id: Database ID of the contribution
        """
        with self.lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Get or create current training round
                cursor.execute("""
                    SELECT round_id FROM training_rounds
                    WHERE model_name = ? AND status = 'in_progress'
                    ORDER BY round_id DESC LIMIT 1
                """, (model_name,))
                
                result = cursor.fetchone()
                if result:
                    round_id = result[0]
                else:
                    # Create new training round
                    cursor.execute("""
                        INSERT INTO training_rounds (model_name, participating_hospitals)
                        VALUES (?, 0)
                    """, (model_name,))
                    round_id = cursor.lastrowid
                
                # Add contribution
                cursor.execute("""
                    INSERT INTO hospital_contributions 
                    (round_id, hospital_id, model_name, gradient_norm, epsilon_used)
                    VALUES (?, ?, ?, ?, ?)
                """, (round_id, hospital_id, model_name, gradient_norm, epsilon_used))
                
                contribution_id = cursor.lastrowid
                
                # Update hospital stats
                cursor.execute("""
                    INSERT INTO hospital_stats (hospital_id, total_contributions, last_contribution, epsilon_budget_used)
                    VALUES (?, 1, CURRENT_TIMESTAMP, ?)
                    ON CONFLICT(hospital_id) DO UPDATE SET
                        total_contributions = total_contributions + 1,
                        last_contribution = CURRENT_TIMESTAMP,
                        epsilon_budget_used = epsilon_budget_used + ?
                """, (hospital_id, epsilon_used, epsilon_used))
                
                # Update round statistics
                cursor.execute("""
                    UPDATE training_rounds
                    SET participating_hospitals = (
                        SELECT COUNT(DISTINCT hospital_id)
                        FROM hospital_contributions
                        WHERE round_id = ?
                    ),
                    epsilon_spent = epsilon_spent + ?
                    WHERE round_id = ?
                """, (round_id, epsilon_used, round_id))
                
                conn.commit()
                
                logger.info(f"Recorded contribution from {hospital_id} for {model_name}")
                return contribution_id
    
    def save_gradients(
        self,
        hospital_id: str,
        model_name: str,
        gradients: OrderedDict,
        contribution_id: int
    ):
        """
        Save gradients to filesystem
        
        Args:
            hospital_id: Hospital identifier
            model_name: Model name
            gradients: Gradient dictionary
            contribution_id: Database contribution ID
        """
        gradient_file = self.gradients_dir / f"{model_name}_{hospital_id}_{contribution_id}.pt"
        
        try:
            torch.save(gradients, gradient_file)
            logger.info(f"Saved gradients to {gradient_file}")
        except Exception as e:
            logger.error(f"Failed to save gradients: {e}")
    
    def load_gradients(
        self,
        model_name: str,
        round_id: Optional[int] = None
    ) -> List[Tuple[str, OrderedDict]]:
        """
        Load gradients for a training round
        
        Args:
            model_name: Model name
            round_id: Training round ID (latest if None)
            
        Returns:
            List of (hospital_id, gradients) tuples
        """
        with self.lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Get contributions for round
                if round_id is None:
                    cursor.execute("""
                        SELECT c.hospital_id, c.contribution_id
                        FROM hospital_contributions c
                        JOIN training_rounds r ON c.round_id = r.round_id
                        WHERE c.model_name = ? AND r.status = 'in_progress'
                        ORDER BY c.timestamp DESC
                    """, (model_name,))
                else:
                    cursor.execute("""
                        SELECT hospital_id, contribution_id
                        FROM hospital_contributions
                        WHERE round_id = ? AND model_name = ?
                    """, (round_id, model_name))
                
                contributions = cursor.fetchall()
        
        # Load gradient files
        gradients_list = []
        for hospital_id, contribution_id in contributions:
            gradient_file = self.gradients_dir / f"{model_name}_{hospital_id}_{contribution_id}.pt"
            
            if gradient_file.exists():
                try:
                    gradients = torch.load(gradient_file)
                    gradients_list.append((hospital_id, gradients))
                except Exception as e:
                    logger.error(f"Failed to load gradients from {gradient_file}: {e}")
        
        return gradients_list
    
    def save_global_model(self, model_name: str, model_state: OrderedDict, round_id: int):
        """
        Save global model weights
        
        Args:
            model_name: Model name
            model_state: Model state dict
            round_id: Training round ID
        """
        model_file = self.weights_dir / f"{model_name}_round_{round_id}.pt"
        latest_file = self.weights_dir / f"{model_name}_latest.pt"
        
        try:
            torch.save(model_state, model_file)
            torch.save(model_state, latest_file)
            logger.info(f"Saved global model to {model_file}")
        except Exception as e:
            logger.error(f"Failed to save global model: {e}")
    
    def load_global_model(self, model_name: str) -> Optional[OrderedDict]:
        """
        Load latest global model weights
        
        Args:
            model_name: Model name
            
        Returns:
            Model state dict or None
        """
        latest_file = self.weights_dir / f"{model_name}_latest.pt"
        
        if latest_file.exists():
            try:
                return torch.load(latest_file)
            except Exception as e:
                logger.error(f"Failed to load global model: {e}")
                return None
        
        return None
    
    def get_federated_stats(self) -> Dict:
        """
        Get overall federated learning statistics
        
        Returns:
            Statistics dictionary
        """
        with self.lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Total training rounds
                cursor.execute("SELECT COUNT(*) FROM training_rounds WHERE status = 'completed'")
                total_rounds = cursor.fetchone()[0]
                
                # Active hospitals
                cursor.execute("SELECT COUNT(*) FROM hospital_stats WHERE status = 'active'")
                active_hospitals = cursor.fetchone()[0]
                
                # Total contributions
                cursor.execute("SELECT COUNT(*) FROM hospital_contributions")
                total_contributions = cursor.fetchone()[0]
                
                # Average epsilon spent
                cursor.execute("SELECT AVG(epsilon_budget_used) FROM hospital_stats")
                avg_epsilon = cursor.fetchone()[0] or 0.0
                
                # Latest model accuracy
                cursor.execute("""
                    SELECT accuracy FROM model_metrics
                    ORDER BY timestamp DESC LIMIT 1
                """)
                result = cursor.fetchone()
                latest_accuracy = result[0] if result else 0.0
                
                return {
                    "total_rounds": total_rounds,
                    "active_hospitals": active_hospitals,
                    "total_contributions": total_contributions,
                    "average_epsilon": round(avg_epsilon, 3),
                    "latest_accuracy": round(latest_accuracy, 3)
                }
    
    def get_hospital_stats(self) -> List[Dict]:
        """
        Get statistics for all hospitals
        
        Returns:
            List of hospital statistics
        """
        with self.lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute("""
                    SELECT 
                        hospital_id,
                        total_contributions,
                        total_inferences,
                        last_contribution,
                        epsilon_budget_used,
                        status
                    FROM hospital_stats
                    ORDER BY total_contributions DESC
                """)
                
                hospitals = []
                for row in cursor.fetchall():
                    hospitals.append({
                        "hospital_id": row[0],
                        "total_contributions": row[1],
                        "total_inferences": row[2],
                        "last_contribution": row[3],
                        "epsilon_budget_used": round(row[4], 3),
                        "status": row[5]
                    })
                
                return hospitals
    
    def update_model_accuracy(self, model_name: str, accuracy: float):
        """
        Update model accuracy after evaluation
        
        Args:
            model_name: Model name
            accuracy: Accuracy value (0-1)
        """
        with self.lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute("""
                    INSERT INTO model_metrics (model_name, accuracy)
                    VALUES (?, ?)
                """, (model_name, accuracy))
                
                conn.commit()
                
                logger.info(f"Updated {model_name} accuracy to {accuracy:.3f}")
    
    def complete_training_round(self, round_id: int, accuracy: float, loss: float):
        """
        Mark training round as completed
        
        Args:
            round_id: Training round ID
            accuracy: Global model accuracy
            loss: Global model loss
        """
        with self.lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute("""
                    UPDATE training_rounds
                    SET status = 'completed',
                        global_accuracy = ?,
                        global_loss = ?
                    WHERE round_id = ?
                """, (accuracy, loss, round_id))
                
                conn.commit()
                
                logger.info(f"Completed training round {round_id}")
    
    def increment_inference_count(self, hospital_id: str):
        """
        Increment inference count for a hospital
        
        Args:
            hospital_id: Hospital identifier
        """
        with self.lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute("""
                    INSERT INTO hospital_stats (hospital_id, total_inferences)
                    VALUES (?, 1)
                    ON CONFLICT(hospital_id) DO UPDATE SET
                        total_inferences = total_inferences + 1
                """, (hospital_id,))
                
                conn.commit()
