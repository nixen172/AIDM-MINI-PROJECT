import sqlite3
import hashlib
import datetime
import json

class UserDatabase:
    def __init__(self, db_path="users.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize database tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Users table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP
            )
        ''')
        
        # Predictions history table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                image_path TEXT,
                predicted_class TEXT,
                confidence REAL,
                top_predictions TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')
        
        # User statistics table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_stats (
                user_id INTEGER PRIMARY KEY,
                total_predictions INTEGER DEFAULT 0,
                total_co2_saved REAL DEFAULT 0,
                total_energy_saved REAL DEFAULT 0,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def create_user(self, username, email, password):
        """Create a new user"""
        password_hash = hashlib.sha256(password.encode()).hexdigest()
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                INSERT INTO users (username, email, password_hash)
                VALUES (?, ?, ?)
            ''', (username, email, password_hash))
            
            user_id = cursor.lastrowid
            
            # Initialize user stats
            cursor.execute('''
                INSERT INTO user_stats (user_id) VALUES (?)
            ''', (user_id,))
            
            conn.commit()
            return True, "User created successfully!"
        except sqlite3.IntegrityError:
            return False, "Username or email already exists!"
        finally:
            conn.close()
    
    def verify_user(self, username, password):
        """Verify user credentials"""
        password_hash = hashlib.sha256(password.encode()).hexdigest()
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, username, email FROM users 
            WHERE username = ? AND password_hash = ?
        ''', (username, password_hash))
        
        user = cursor.fetchone()
        
        if user:
            # Update last login
            cursor.execute('''
                UPDATE users SET last_login = ? WHERE id = ?
            ''', (datetime.datetime.now(), user[0]))
            conn.commit()
            
            conn.close()
            return True, {"id": user[0], "username": user[1], "email": user[2]}
        else:
            conn.close()
            return False, "Invalid username or password!"
    
    def save_prediction(self, user_id, image_path, predicted_class, confidence, top_predictions):
        """Save prediction to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Save prediction
        cursor.execute('''
            INSERT INTO predictions (user_id, image_path, predicted_class, confidence, top_predictions)
            VALUES (?, ?, ?, ?, ?)
        ''', (user_id, image_path, predicted_class, confidence, json.dumps(top_predictions)))
        
        # Update user stats
        cursor.execute('''
            UPDATE user_stats 
            SET total_predictions = total_predictions + 1,
                last_updated = ?
            WHERE user_id = ?
        ''', (datetime.datetime.now(), user_id))
        
        conn.commit()
        prediction_id = cursor.lastrowid
        conn.close()
        
        return prediction_id
    
    def get_user_stats(self, user_id):
        """Get user statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT total_predictions, total_co2_saved, total_energy_saved
            FROM user_stats WHERE user_id = ?
        ''', (user_id,))
        
        stats = cursor.fetchone()
        conn.close()
        
        if stats:
            return {
                "total_predictions": stats[0],
                "total_co2_saved": stats[1],
                "total_energy_saved": stats[2]
            }
        return None
    
    def get_prediction_history(self, user_id, limit=10):
        """Get user's prediction history"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT predicted_class, confidence, timestamp, top_predictions
            FROM predictions 
            WHERE user_id = ?
            ORDER BY timestamp DESC
            LIMIT ?
        ''', (user_id, limit))
        
        history = cursor.fetchall()
        conn.close()
        
        return [
            {
                "predicted_class": row[0],
                "confidence": row[1],
                "timestamp": row[2],
                "top_predictions": json.loads(row[3])
            }
            for row in history
        ]

# Global database instance
db = UserDatabase()