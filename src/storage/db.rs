use std::path::Path;

use anyhow::{Context, Result};
use chrono::Utc;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};

use crate::vision::math::{bytes_to_embedding, embedding_to_bytes};

/// Enrolled face record stored in SQLite with its float32 embedding vector.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceRecord {
    pub id: i64,
    pub name: String,
    pub embedding: Vec<f32>,
    pub created_at: String,
}

/// Logged recognition, object sighting, or spoof-alert event.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventRecord {
    pub id: i64,
    pub event_type: String,
    pub subject: String,
    pub confidence: f32,
    pub depth_mm: Option<f32>,
    pub is_live: Option<bool>,
    pub details: String,
    pub created_at: String,
}

/// Local SQLite database wrapper for enrolled faces and event logs.
pub struct Database {
    conn: Connection,
}

impl Database {
    /// Opens or creates a SQLite database file at `path` and ensures the schema exists.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let conn = Connection::open(path.as_ref())
            .with_context(|| format!("failed to open SQLite DB at {:?}", path.as_ref()))?;
        let db = Self { conn };
        db.init_schema()?;
        Ok(db)
    }

    /// Creates an in-memory SQLite database (useful for tests).
    #[allow(dead_code)]
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory().context("failed to open in-memory SQLite DB")?;
        let db = Self { conn };
        db.init_schema()?;
        Ok(db)
    }

    fn init_schema(&self) -> Result<()> {
        self.conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS faces (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                name        TEXT NOT NULL,
                embedding   BLOB NOT NULL,
                created_at  TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS events (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type  TEXT NOT NULL,
                subject     TEXT NOT NULL,
                confidence  REAL NOT NULL,
                depth_mm    REAL,
                is_live     INTEGER,
                details     TEXT NOT NULL DEFAULT '',
                created_at  TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_events_created_at
                ON events (created_at DESC, id DESC);
            ",
        )?;
        Ok(())
    }

    /// Inserts a new enrolled face and returns its row ID.
    pub fn enroll_face(&self, name: &str, embedding: &[f32]) -> Result<i64> {
        let clean_name = name.trim();
        anyhow::ensure!(!clean_name.is_empty(), "face name cannot be empty");
        anyhow::ensure!(!embedding.is_empty(), "face embedding cannot be empty");

        let blob = embedding_to_bytes(embedding);
        let created_at = Utc::now().to_rfc3339();
        self.conn.execute(
            "INSERT INTO faces (name, embedding, created_at) VALUES (?1, ?2, ?3)",
            params![clean_name, blob, created_at],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Lists all enrolled faces sorted by creation order.
    pub fn list_faces(&self) -> Result<Vec<FaceRecord>> {
        let mut stmt = self
            .conn
            .prepare("SELECT id, name, embedding, created_at FROM faces ORDER BY id ASC")?;
        let rows = stmt.query_map([], |row| {
            let blob: Vec<u8> = row.get(2)?;
            Ok(FaceRecord {
                id: row.get(0)?,
                name: row.get(1)?,
                embedding: bytes_to_embedding(&blob),
                created_at: row.get(3)?,
            })
        })?;

        let mut faces = Vec::new();
        for row in rows {
            faces.push(row?);
        }
        Ok(faces)
    }

    /// Deletes an enrolled face by ID. Returns true if a row was removed.
    pub fn delete_face(&self, id: i64) -> Result<bool> {
        let changed = self
            .conn
            .execute("DELETE FROM faces WHERE id = ?1", params![id])?;
        Ok(changed > 0)
    }

    /// Logs a vision or security event and returns its row ID.
    pub fn log_event(
        &self,
        event_type: &str,
        subject: &str,
        confidence: f32,
        depth_mm: Option<f32>,
        is_live: Option<bool>,
        details: &str,
    ) -> Result<i64> {
        let created_at = Utc::now().to_rfc3339();
        let is_live_int = is_live.map(|b| if b { 1i64 } else { 0i64 });
        self.conn.execute(
            "INSERT INTO events (event_type, subject, confidence, depth_mm, is_live, details, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                event_type,
                subject,
                confidence as f64,
                depth_mm.map(|v| v as f64),
                is_live_int,
                details,
                created_at
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Fetches the most recent `limit` events, newest first.
    pub fn recent_events(&self, limit: usize) -> Result<Vec<EventRecord>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, event_type, subject, confidence, depth_mm, is_live, details, created_at
             FROM events
             ORDER BY id DESC
             LIMIT ?1",
        )?;

        let rows = stmt.query_map(params![limit as i64], |row| {
            let depth_opt: Option<f64> = row.get(4)?;
            let live_opt: Option<i64> = row.get(5)?;
            Ok(EventRecord {
                id: row.get(0)?,
                event_type: row.get(1)?,
                subject: row.get(2)?,
                confidence: row.get::<_, f64>(3)? as f32,
                depth_mm: depth_opt.map(|v| v as f32),
                is_live: live_opt.map(|v| v != 0),
                details: row.get(6)?,
                created_at: row.get(7)?,
            })
        })?;

        let mut events = Vec::new();
        for row in rows {
            events.push(row?);
        }
        Ok(events)
    }

    /// Clears all logged events.
    pub fn clear_events(&self) -> Result<()> {
        self.conn.execute("DELETE FROM events", [])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_face_and_event_crud() {
        let db = Database::open_in_memory().unwrap();
        let emb = vec![0.1f32, 0.2, 0.3, 0.4];

        let face_id = db.enroll_face("Alice", &emb).unwrap();
        let faces = db.list_faces().unwrap();
        assert_eq!(faces.len(), 1);
        assert_eq!(faces[0].id, face_id);
        assert_eq!(faces[0].name, "Alice");
        assert_eq!(faces[0].embedding, emb);

        let event_id = db
            .log_event("FACE_MATCH", "Alice", 0.92, Some(1050.0), Some(true), "Verified")
            .unwrap();
        let events = db.recent_events(10).unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].id, event_id);
        assert_eq!(events[0].subject, "Alice");
        assert_eq!(events[0].is_live, Some(true));

        assert!(db.delete_face(face_id).unwrap());
        assert!(db.list_faces().unwrap().is_empty());

        db.clear_events().unwrap();
        assert!(db.recent_events(10).unwrap().is_empty());
    }
}
