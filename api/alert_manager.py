"""
Alert and Monitoring System
Sends notifications for critical events via email/SMS/Slack
"""
import asyncio
import smtplib
import logging
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from pathlib import Path
import json
import sqlite3

logger = logging.getLogger(__name__)

class AlertLevel:
    """Alert severity levels"""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"

class AlertManager:
    """Manages system alerts and notifications"""
    
    def __init__(self,
                 smtp_server: str = None,
                 smtp_port: int = 587,
                 smtp_user: str = None,
                 smtp_pass: str = None,
                 alert_email: str = None,
                 slack_webhook: str = None):
        
        self.smtp_server = smtp_server
        self.smtp_port = smtp_port
        self.smtp_user = smtp_user
        self.smtp_pass = smtp_pass
        self.alert_email = alert_email
        self.slack_webhook = slack_webhook
        
        # Track alert history to prevent spam
        self.alert_history = {}
        self.cooldown_minutes = 15  # Don't send same alert within 15 min
        
        # Initialize alerts database
        self.init_database()
        
        # Monitoring thresholds
        self.thresholds = {
            'accuracy_drop': 0.10,  # Alert if accuracy drops 10%
            'disk_space_low': 10 * 1024 * 1024 * 1024,  # 10 GB
            'error_rate_high': 0.05,  # 5% error rate
            'response_time_high': 10.0,  # 10 seconds
            'queue_size_high': 100
        }
        
        logger.info("Alert system initialized")
        if smtp_server:
            logger.info(f"Email alerts enabled: {alert_email}")
        if slack_webhook:
            logger.info("Slack alerts enabled")
    
    def init_database(self):
        """Initialize alerts database"""
        conn = sqlite3.connect("labeled_data.db")
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS system_alerts (
                alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                level TEXT NOT NULL,
                category TEXT NOT NULL,
                message TEXT NOT NULL,
                details TEXT,
                resolved BOOLEAN DEFAULT 0,
                resolved_at TIMESTAMP,
                notified BOOLEAN DEFAULT 0
            )
        """)
        
        conn.commit()
        conn.close()
    
    async def send_alert(self, 
                        level: str,
                        category: str,
                        message: str,
                        details: Dict = None) -> bool:
        """
        Send alert notification
        
        Args:
            level: AlertLevel (info, warning, error, critical)
            category: Alert category (system, model, security, backup)
            message: Alert message
            details: Additional details
        
        Returns:
            True if alert sent successfully
        """
        # Check cooldown
        alert_key = f"{category}:{message}"
        if alert_key in self.alert_history:
            last_sent = self.alert_history[alert_key]
            if datetime.now() - last_sent < timedelta(minutes=self.cooldown_minutes):
                logger.debug(f"Alert suppressed (cooldown): {message}")
                return False
        
        # Log alert to database
        self._log_alert(level, category, message, details)
        
        # Update cooldown
        self.alert_history[alert_key] = datetime.now()
        
        # Send notifications
        success = True
        
        if level in [AlertLevel.ERROR, AlertLevel.CRITICAL]:
            # Send email for serious alerts
            if self.smtp_server and self.alert_email:
                email_success = await self._send_email_alert(level, category, message, details)
                success = success and email_success
            
            # Send Slack notification
            if self.slack_webhook:
                slack_success = await self._send_slack_alert(level, category, message, details)
                success = success and slack_success
        
        if success:
            logger.info(f"[Alert] {level.upper()}: {message}")
        
        return success
    
    def _log_alert(self, level: str, category: str, message: str, details: Dict = None):
        """Log alert to database"""
        conn = sqlite3.connect("labeled_data.db")
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO system_alerts (level, category, message, details, notified)
            VALUES (?, ?, ?, ?, ?)
        """, (level, category, message, json.dumps(details) if details else None, True))
        
        conn.commit()
        conn.close()
    
    async def _send_email_alert(self, level: str, category: str, message: str, details: Dict = None) -> bool:
        """Send email notification"""
        try:
            # Create message
            msg = MIMEMultipart()
            msg['From'] = self.smtp_user
            msg['To'] = self.alert_email
            msg['Subject'] = f"[{level.upper()}] Medical AI System Alert: {category}"
            
            # Email body
            body = f"""
Medical AI Inference Server Alert

Level: {level.upper()}
Category: {category}
Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Message:
{message}

"""
            if details:
                body += "\nDetails:\n"
                for key, value in details.items():
                    body += f"  {key}: {value}\n"
            
            body += "\n---\nThis is an automated alert from the Medical AI Inference Server"
            
            msg.attach(MIMEText(body, 'plain'))
            
            # Send email
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.smtp_user, self.smtp_pass)
                server.send_message(msg)
            
            logger.info(f"Email alert sent: {message}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to send email alert: {e}")
            return False
    
    async def _send_slack_alert(self, level: str, category: str, message: str, details: Dict = None) -> bool:
        """Send Slack notification"""
        try:
            import aiohttp
            
            # Color coding
            colors = {
                AlertLevel.INFO: "#36a64f",
                AlertLevel.WARNING: "#ff9900",
                AlertLevel.ERROR: "#ff0000",
                AlertLevel.CRITICAL: "#8B0000"
            }
            
            # Slack message payload
            payload = {
                "attachments": [
                    {
                        "color": colors.get(level, "#808080"),
                        "title": f"{level.upper()}: {category}",
                        "text": message,
                        "fields": [
                            {
                                "title": "Time",
                                "value": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                                "short": True
                            }
                        ],
                        "footer": "Medical AI Inference Server",
                        "ts": int(datetime.now().timestamp())
                    }
                ]
            }
            
            # Add details
            if details:
                for key, value in details.items():
                    payload["attachments"][0]["fields"].append({
                        "title": key,
                        "value": str(value),
                        "short": True
                    })
            
            # Send to Slack
            async with aiohttp.ClientSession() as session:
                async with session.post(self.slack_webhook, json=payload) as response:
                    if response.status == 200:
                        logger.info(f"Slack alert sent: {message}")
                        return True
                    else:
                        logger.error(f"Slack alert failed: {response.status}")
                        return False
            
        except Exception as e:
            logger.error(f"Failed to send Slack alert: {e}")
            return False
    
    async def check_system_health(self):
        """Monitor system health and send alerts if needed"""
        try:
            # Check disk space
            import shutil
            disk_usage = shutil.disk_usage(".")
            
            if disk_usage.free < self.thresholds['disk_space_low']:
                await self.send_alert(
                    AlertLevel.WARNING,
                    "system",
                    "Low disk space detected",
                    {
                        "free_space": f"{disk_usage.free / (1024**3):.2f} GB",
                        "threshold": f"{self.thresholds['disk_space_low'] / (1024**3):.2f} GB"
                    }
                )
            
            # Check database size
            db_path = Path("labeled_data.db")
            if db_path.exists():
                db_size = db_path.stat().st_size
                if db_size > 5 * 1024 * 1024 * 1024:  # 5 GB
                    await self.send_alert(
                        AlertLevel.INFO,
                        "system",
                        "Database size growing large",
                        {"size": f"{db_size / (1024**3):.2f} GB"}
                    )
            
        except Exception as e:
            logger.error(f"Health check failed: {e}")
    
    async def check_model_performance(self):
        """Monitor model accuracy and send alerts if degraded"""
        try:
            conn = sqlite3.connect("labeled_data.db")
            cursor = conn.cursor()
            
            # Get recent agreement rate
            cursor.execute("""
                SELECT 
                    COUNT(*) as total,
                    SUM(CASE WHEN ai_prediction = radiologist_label THEN 1 ELSE 0 END) as agreed
                FROM labeled_data
                WHERE status = 'reviewed'
                AND created_at > datetime('now', '-7 days')
            """)
            
            row = cursor.fetchone()
            conn.close()
            
            if row and row[0] > 10:  # At least 10 samples
                total, agreed = row
                agreement_rate = agreed / total
                
                # Check if accuracy dropped
                if agreement_rate < 0.70:  # Below 70%
                    await self.send_alert(
                        AlertLevel.WARNING,
                        "model",
                        "Model agreement rate dropped",
                        {
                            "agreement_rate": f"{agreement_rate*100:.1f}%",
                            "samples": total,
                            "threshold": "70%"
                        }
                    )
            
        except Exception as e:
            logger.error(f"Model performance check failed: {e}")
    
    async def check_error_rate(self):
        """Monitor system error rate"""
        try:
            # Check recent logs for errors
            logs_dir = Path("logs")
            if not logs_dir.exists():
                return
            
            # Read recent log file
            log_files = sorted(logs_dir.glob("*.log"), key=lambda x: x.stat().st_mtime, reverse=True)
            
            if log_files:
                log_file = log_files[0]
                
                # Count errors in last hour of logs
                with open(log_file, 'r') as f:
                    lines = f.readlines()[-1000:]  # Last 1000 lines
                
                error_count = sum(1 for line in lines if 'ERROR' in line or 'CRITICAL' in line)
                total_lines = len(lines)
                
                if total_lines > 0:
                    error_rate = error_count / total_lines
                    
                    if error_rate > self.thresholds['error_rate_high']:
                        await self.send_alert(
                            AlertLevel.ERROR,
                            "system",
                            "High error rate detected",
                            {
                                "error_rate": f"{error_rate*100:.1f}%",
                                "errors": error_count,
                                "threshold": f"{self.thresholds['error_rate_high']*100:.1f}%"
                            }
                        )
            
        except Exception as e:
            logger.error(f"Error rate check failed: {e}")
    
    async def monitor_continuously(self):
        """Background monitoring task"""
        logger.info("[Monitoring] Continuous monitoring started")
        
        while True:
            try:
                # Run health checks every 5 minutes
                await self.check_system_health()
                await asyncio.sleep(300)  # 5 minutes
                
                await self.check_model_performance()
                await asyncio.sleep(300)
                
                await self.check_error_rate()
                await asyncio.sleep(300)
                
            except Exception as e:
                logger.error(f"[Monitoring] Error in continuous monitoring: {e}")
                await asyncio.sleep(60)
    
    def get_recent_alerts(self, limit: int = 50, level: str = None) -> List[Dict]:
        """Get recent alerts from database"""
        conn = sqlite3.connect("labeled_data.db")
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        query = "SELECT * FROM system_alerts WHERE 1=1"
        params = []
        
        if level:
            query += " AND level = ?"
            params.append(level)
        
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        
        cursor.execute(query, params)
        alerts = [dict(row) for row in cursor.fetchall()]
        conn.close()
        
        return alerts
    
    def resolve_alert(self, alert_id: int) -> bool:
        """Mark alert as resolved"""
        conn = sqlite3.connect("labeled_data.db")
        cursor = conn.cursor()
        
        cursor.execute("""
            UPDATE system_alerts
            SET resolved = 1, resolved_at = CURRENT_TIMESTAMP
            WHERE alert_id = ?
        """, (alert_id,))
        
        conn.commit()
        success = cursor.rowcount > 0
        conn.close()
        
        return success

# Singleton instance
_alert_manager = None

def get_alert_manager(smtp_server: str = None,
                     smtp_port: int = 587,
                     smtp_user: str = None,
                     smtp_pass: str = None,
                     alert_email: str = None,
                     slack_webhook: str = None) -> AlertManager:
    """Get singleton alert manager instance"""
    global _alert_manager
    if _alert_manager is None:
        _alert_manager = AlertManager(
            smtp_server, smtp_port, smtp_user, 
            smtp_pass, alert_email, slack_webhook
        )
    return _alert_manager
