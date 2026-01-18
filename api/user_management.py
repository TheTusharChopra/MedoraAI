"""
User Management System for Medical Inference Server
Replaces hardcoded radiologist IDs with proper multi-user support
"""
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List
import bcrypt
import secrets
from pydantic import BaseModel, EmailStr, validator

# Models
class User(BaseModel):
    user_id: str
    username: str
    email: EmailStr
    role: str  # 'admin', 'radiologist', 'viewer'
    hospital_id: Optional[str] = None
    full_name: Optional[str] = None
    is_active: bool = True
    created_at: Optional[datetime] = None
    last_login: Optional[datetime] = None
    
class UserCreate(BaseModel):
    username: str
    email: EmailStr
    password: str
    role: str = 'radiologist'
    hospital_id: Optional[str] = None
    full_name: Optional[str] = None
    
    @validator('role')
    def validate_role(cls, v):
        allowed_roles = ['admin', 'radiologist', 'viewer', 'hospital_admin']
        if v not in allowed_roles:
            raise ValueError(f'Role must be one of {allowed_roles}')
        return v
    
    @validator('password')
    def validate_password(cls, v):
        if len(v) < 8:
            raise ValueError('Password must be at least 8 characters')
        if not any(c.isupper() for c in v):
            raise ValueError('Password must contain uppercase letter')
        if not any(c.islower() for c in v):
            raise ValueError('Password must contain lowercase letter')
        if not any(c.isdigit() for c in v):
            raise ValueError('Password must contain digit')
        return v

class UserUpdate(BaseModel):
    full_name: Optional[str] = None
    email: Optional[EmailStr] = None
    hospital_id: Optional[str] = None
    is_active: Optional[bool] = None

class PasswordChange(BaseModel):
    old_password: str
    new_password: str
    
    @validator('new_password')
    def validate_password(cls, v):
        if len(v) < 8:
            raise ValueError('Password must be at least 8 characters')
        return v

class UserManager:
    """Manages user accounts, authentication, and permissions"""
    
    def __init__(self, db_path: str = "labeled_data.db"):
        self.db_path = Path(db_path)
        self.init_database()
    
    def get_connection(self):
        """Get database connection"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def init_database(self):
        """Initialize user management tables"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Users table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL,
                hospital_id TEXT,
                full_name TEXT,
                is_active BOOLEAN DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP,
                failed_login_attempts INTEGER DEFAULT 0,
                locked_until TIMESTAMP
            )
        """)
        
        # Sessions table (for token blacklist/revocation)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_sessions (
                session_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                token_jti TEXT UNIQUE NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                expires_at TIMESTAMP NOT NULL,
                is_revoked BOOLEAN DEFAULT 0,
                ip_address TEXT,
                user_agent TEXT,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            )
        """)
        
        # Permissions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS permissions (
                permission_id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                resource TEXT NOT NULL,
                action TEXT NOT NULL,
                UNIQUE(role, resource, action)
            )
        """)
        
        # Audit trail for user actions
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_audit_log (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                action TEXT NOT NULL,
                resource_type TEXT,
                resource_id TEXT,
                ip_address TEXT,
                user_agent TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                details TEXT
            )
        """)
        
        conn.commit()
        
        # Insert default permissions
        self._setup_default_permissions(cursor)
        
        # Create default admin if no users exist
        cursor.execute("SELECT COUNT(*) FROM users")
        if cursor.fetchone()[0] == 0:
            self._create_default_admin(cursor)
        
        conn.commit()
        conn.close()
    
    def _setup_default_permissions(self, cursor):
        """Setup role-based permissions"""
        permissions = [
            # Admin permissions
            ('admin', 'users', 'create'),
            ('admin', 'users', 'read'),
            ('admin', 'users', 'update'),
            ('admin', 'users', 'delete'),
            ('admin', 'models', 'upload'),
            ('admin', 'models', 'delete'),
            ('admin', 'system', 'configure'),
            ('admin', 'reviews', 'read'),
            ('admin', 'reviews', 'delete'),
            
            # Radiologist permissions
            ('radiologist', 'reviews', 'create'),
            ('radiologist', 'reviews', 'read'),
            ('radiologist', 'reviews', 'update'),
            ('radiologist', 'inference', 'request'),
            ('radiologist', 'training', 'trigger'),
            
            # Hospital admin permissions
            ('hospital_admin', 'users', 'read'),
            ('hospital_admin', 'users', 'create'),  # Only for their hospital
            ('hospital_admin', 'reviews', 'read'),  # Only for their hospital
            ('hospital_admin', 'models', 'read'),
            
            # Viewer permissions (read-only)
            ('viewer', 'reviews', 'read'),
            ('viewer', 'models', 'read'),
        ]
        
        for role, resource, action in permissions:
            cursor.execute("""
                INSERT OR IGNORE INTO permissions (role, resource, action)
                VALUES (?, ?, ?)
            """, (role, resource, action))
    
    def _create_default_admin(self, cursor):
        """Create default admin account"""
        admin_password = secrets.token_urlsafe(16)
        password_hash = bcrypt.hashpw(admin_password.encode(), bcrypt.gensalt())
        
        user_id = f"user_{secrets.token_urlsafe(16)}"
        
        cursor.execute("""
            INSERT INTO users (user_id, username, email, password_hash, role, full_name)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            user_id,
            'admin',
            'admin@hospital.local',
            password_hash.decode(),
            'admin',
            'System Administrator'
        ))
        
        print("\n" + "="*70)
        print("DEFAULT ADMIN ACCOUNT CREATED")
        print("="*70)
        print(f"Username: admin")
        print(f"Password: {admin_password}")
        print("\n⚠️  CHANGE THIS PASSWORD IMMEDIATELY AFTER FIRST LOGIN!")
        print("="*70 + "\n")
    
    def create_user(self, user_data: UserCreate) -> Dict:
        """Create new user account"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        try:
            # Check if username or email already exists
            cursor.execute("""
                SELECT user_id FROM users 
                WHERE username = ? OR email = ?
            """, (user_data.username, user_data.email))
            
            if cursor.fetchone():
                raise ValueError("Username or email already exists")
            
            # Hash password
            password_hash = bcrypt.hashpw(
                user_data.password.encode(),
                bcrypt.gensalt()
            )
            
            # Generate user ID
            user_id = f"user_{secrets.token_urlsafe(16)}"
            
            # Insert user
            cursor.execute("""
                INSERT INTO users (
                    user_id, username, email, password_hash, 
                    role, hospital_id, full_name
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                user_id,
                user_data.username,
                user_data.email,
                password_hash.decode(),
                user_data.role,
                user_data.hospital_id,
                user_data.full_name
            ))
            
            conn.commit()
            
            # Return user info (without password)
            return {
                'user_id': user_id,
                'username': user_data.username,
                'email': user_data.email,
                'role': user_data.role,
                'hospital_id': user_data.hospital_id,
                'full_name': user_data.full_name
            }
            
        except Exception as e:
            conn.rollback()
            raise
        finally:
            conn.close()
    
    def authenticate(self, username: str, password: str, ip_address: str = None) -> Optional[Dict]:
        """Authenticate user and return user info"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        try:
            # Get user
            cursor.execute("""
                SELECT * FROM users WHERE username = ? AND is_active = 1
            """, (username,))
            
            user_row = cursor.fetchone()
            
            if not user_row:
                return None
            
            user = dict(user_row)
            
            # Check if account is locked
            if user['locked_until']:
                locked_until = datetime.fromisoformat(user['locked_until'])
                if datetime.now() < locked_until:
                    raise ValueError(f"Account locked until {locked_until}")
                else:
                    # Unlock account
                    cursor.execute("""
                        UPDATE users 
                        SET locked_until = NULL, failed_login_attempts = 0
                        WHERE user_id = ?
                    """, (user['user_id'],))
                    conn.commit()
            
            # Verify password
            if not bcrypt.checkpw(password.encode(), user['password_hash'].encode()):
                # Increment failed attempts
                failed_attempts = user['failed_login_attempts'] + 1
                
                cursor.execute("""
                    UPDATE users 
                    SET failed_login_attempts = ?
                    WHERE user_id = ?
                """, (failed_attempts, user['user_id']))
                
                # Lock account after 5 failed attempts
                if failed_attempts >= 5:
                    lock_until = datetime.now().timestamp() + 1800  # 30 minutes
                    cursor.execute("""
                        UPDATE users 
                        SET locked_until = datetime(?, 'unixepoch')
                        WHERE user_id = ?
                    """, (lock_until, user['user_id']))
                
                conn.commit()
                return None
            
            # Successful login - reset failed attempts
            cursor.execute("""
                UPDATE users 
                SET failed_login_attempts = 0,
                    last_login = CURRENT_TIMESTAMP
                WHERE user_id = ?
            """, (user['user_id'],))
            
            conn.commit()
            
            # Return user info (without password)
            return {
                'user_id': user['user_id'],
                'username': user['username'],
                'email': user['email'],
                'role': user['role'],
                'hospital_id': user['hospital_id'],
                'full_name': user['full_name'],
                'last_login': user['last_login']
            }
            
        finally:
            conn.close()
    
    def get_user(self, user_id: str) -> Optional[Dict]:
        """Get user by ID"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT user_id, username, email, role, hospital_id, 
                   full_name, is_active, created_at, last_login
            FROM users 
            WHERE user_id = ?
        """, (user_id,))
        
        user_row = cursor.fetchone()
        conn.close()
        
        return dict(user_row) if user_row else None
    
    def get_user_by_username(self, username: str) -> Optional[Dict]:
        """Get user by username"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT user_id, username, email, role, hospital_id, 
                   full_name, is_active, created_at, last_login
            FROM users 
            WHERE username = ?
        """, (username,))
        
        user_row = cursor.fetchone()
        conn.close()
        
        return dict(user_row) if user_row else None
    
    def update_user(self, user_id: str, updates: UserUpdate) -> bool:
        """Update user information"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        try:
            update_fields = []
            values = []
            
            if updates.full_name is not None:
                update_fields.append("full_name = ?")
                values.append(updates.full_name)
            
            if updates.email is not None:
                update_fields.append("email = ?")
                values.append(updates.email)
            
            if updates.hospital_id is not None:
                update_fields.append("hospital_id = ?")
                values.append(updates.hospital_id)
            
            if updates.is_active is not None:
                update_fields.append("is_active = ?")
                values.append(updates.is_active)
            
            if not update_fields:
                return False
            
            values.append(user_id)
            
            cursor.execute(f"""
                UPDATE users 
                SET {', '.join(update_fields)}
                WHERE user_id = ?
            """, values)
            
            conn.commit()
            return cursor.rowcount > 0
            
        finally:
            conn.close()
    
    def change_password(self, user_id: str, old_password: str, new_password: str) -> bool:
        """Change user password"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        try:
            # Get current password hash
            cursor.execute("""
                SELECT password_hash FROM users WHERE user_id = ?
            """, (user_id,))
            
            row = cursor.fetchone()
            if not row:
                return False
            
            # Verify old password
            if not bcrypt.checkpw(old_password.encode(), row['password_hash'].encode()):
                return False
            
            # Hash new password
            new_hash = bcrypt.hashpw(new_password.encode(), bcrypt.gensalt())
            
            # Update password
            cursor.execute("""
                UPDATE users 
                SET password_hash = ?
                WHERE user_id = ?
            """, (new_hash.decode(), user_id))
            
            conn.commit()
            return True
            
        finally:
            conn.close()
    
    def delete_user(self, user_id: str) -> bool:
        """Soft delete user (deactivate)"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            UPDATE users 
            SET is_active = 0
            WHERE user_id = ?
        """, (user_id,))
        
        conn.commit()
        success = cursor.rowcount > 0
        conn.close()
        
        return success
    
    def list_users(self, hospital_id: Optional[str] = None, role: Optional[str] = None) -> List[Dict]:
        """List all users (optionally filtered)"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        query = """
            SELECT user_id, username, email, role, hospital_id, 
                   full_name, is_active, created_at, last_login
            FROM users 
            WHERE 1=1
        """
        params = []
        
        if hospital_id:
            query += " AND hospital_id = ?"
            params.append(hospital_id)
        
        if role:
            query += " AND role = ?"
            params.append(role)
        
        query += " ORDER BY created_at DESC"
        
        cursor.execute(query, params)
        users = [dict(row) for row in cursor.fetchall()]
        conn.close()
        
        return users
    
    def has_permission(self, user_id: str, resource: str, action: str) -> bool:
        """Check if user has permission for action on resource"""
        user = self.get_user(user_id)
        if not user or not user['is_active']:
            return False
        
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT COUNT(*) FROM permissions
            WHERE role = ? AND resource = ? AND action = ?
        """, (user['role'], resource, action))
        
        has_perm = cursor.fetchone()[0] > 0
        conn.close()
        
        return has_perm
    
    def log_user_action(self, user_id: str, action: str, resource_type: str = None,
                       resource_id: str = None, ip_address: str = None,
                       user_agent: str = None, details: str = None):
        """Log user action for audit trail"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO user_audit_log (
                user_id, action, resource_type, resource_id,
                ip_address, user_agent, details
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (user_id, action, resource_type, resource_id,
              ip_address, user_agent, details))
        
        conn.commit()
        conn.close()
    
    def create_session(self, user_id: str, token_jti: str, expires_at: datetime,
                      ip_address: str = None, user_agent: str = None) -> str:
        """Create session for token tracking"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        session_id = f"session_{secrets.token_urlsafe(32)}"
        
        cursor.execute("""
            INSERT INTO user_sessions (
                session_id, user_id, token_jti, expires_at,
                ip_address, user_agent
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (session_id, user_id, token_jti, expires_at,
              ip_address, user_agent))
        
        conn.commit()
        conn.close()
        
        return session_id
    
    def revoke_session(self, token_jti: str) -> bool:
        """Revoke session (logout)"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            UPDATE user_sessions 
            SET is_revoked = 1
            WHERE token_jti = ?
        """, (token_jti,))
        
        conn.commit()
        success = cursor.rowcount > 0
        conn.close()
        
        return success
    
    def is_token_revoked(self, token_jti: str) -> bool:
        """Check if token has been revoked"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT is_revoked FROM user_sessions
            WHERE token_jti = ?
        """, (token_jti,))
        
        row = cursor.fetchone()
        conn.close()
        
        return row['is_revoked'] if row else False

# Singleton instance
_user_manager = None

def get_user_manager(db_path: str = "labeled_data.db") -> UserManager:
    """Get singleton user manager instance"""
    global _user_manager
    if _user_manager is None:
        _user_manager = UserManager(db_path)
    return _user_manager
